// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Derives what a table knows about a file from what the file knows about itself.

use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use datafusion_common::{ColumnStatistics, Statistics};
use datafusion_physical_expr::equivalence::EquivalenceProperties;
use datafusion_physical_expr::expressions::{CastExpr, Column};
use datafusion_physical_expr::projection::{
    ProjectionExpr, ProjectionExprs, ProjectionMapping,
};
use datafusion_physical_expr::{LexOrdering, PhysicalExpr};

use crate::PhysicalExprAdapterFactory;

/// Maps the statistics and ordering of the columns stored in a file to those of
/// the table columns read from that file.
///
/// A [`PhysicalExprAdapter`] defines each table column as an expression over the
/// stored columns: a cast, a default value for a missing column, or any other
/// expression. This type evaluates statistics and orderings through the same
/// expressions, so they describe the values that a scan returns.
///
/// Use it in a [`TableProvider`] that attaches statistics or orderings from file
/// metadata to a [`PartitionedFile`], which must describe the table columns.
///
/// The mapping depends only on the two schemas. Reuse it for all files with the
/// same schema.
///
/// # Example
///
/// ```
/// # use std::sync::Arc;
/// # use arrow::datatypes::{DataType, Field, Schema};
/// # use datafusion_common::{ColumnStatistics, ScalarValue, Statistics, stats::Precision};
/// # use datafusion_physical_expr_adapter::{
/// #     DefaultPhysicalExprAdapterFactory, FileToTableMapping,
/// # };
/// // The file stores `a` as Int32. The table reads it as Int64 and adds `b`.
/// let file = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
/// let table = Arc::new(Schema::new(vec![
///     Field::new("b", DataType::Utf8, true),
///     Field::new("a", DataType::Int64, true),
/// ]));
/// let mapping =
///     FileToTableMapping::new(&DefaultPhysicalExprAdapterFactory, &table, &file);
///
/// let file_statistics = Statistics::default()
///     .with_num_rows(Precision::Exact(3))
///     .add_column_statistics(
///         ColumnStatistics::new_unknown()
///             .with_max_value(Precision::Exact(ScalarValue::Int32(Some(7)))),
///     );
/// let statistics = mapping.map_statistics(&Arc::new(file_statistics));
/// // `b` is missing from the file, so all of its values are NULL.
/// assert_eq!(statistics.column_statistics[0].null_count, Precision::Exact(3));
/// assert_eq!(
///     statistics.column_statistics[1].max_value,
///     Precision::Exact(ScalarValue::Int64(Some(7)))
/// );
/// ```
///
/// [`PhysicalExprAdapter`]: crate::PhysicalExprAdapter
/// [`TableProvider`]: https://docs.rs/datafusion/latest/datafusion/catalog/trait.TableProvider.html
/// [`PartitionedFile`]: https://docs.rs/datafusion/latest/datafusion/datasource/listing/struct.PartitionedFile.html
#[derive(Debug, Clone)]
pub struct FileToTableMapping {
    logical_file_schema: SchemaRef,
    physical_file_schema: SchemaRef,
    /// One expression per table column. A column whose value cannot be described
    /// has a placeholder here and `false` in `known`.
    exprs: ProjectionExprs,
    known: Vec<bool>,
    /// `None` if some column is not known.
    ordering_mapping: Option<ProjectionMapping>,
    /// The table columns are the stored columns, in the same order.
    is_identity: bool,
}

impl FileToTableMapping {
    /// Creates the mapping for files with the schema `physical_file_schema`.
    ///
    /// `logical_file_schema` is the table schema without partition columns.
    ///
    /// Columns that the adapter cannot rewrite, or rewrites to another type, get
    /// unknown statistics. The scan reports the error if a query reads them.
    pub fn new(
        factory: &dyn PhysicalExprAdapterFactory,
        logical_file_schema: &SchemaRef,
        physical_file_schema: &SchemaRef,
    ) -> Self {
        let adapter = factory
            .create(
                Arc::clone(logical_file_schema),
                Arc::clone(physical_file_schema),
            )
            .ok();
        let mut known = Vec::with_capacity(logical_file_schema.fields().len());
        let exprs = logical_file_schema
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| {
                let column: Arc<dyn PhysicalExpr> =
                    Arc::new(Column::new(field.name(), index));
                let rewritten = adapter
                    .as_ref()
                    .and_then(|adapter| adapter.rewrite(Arc::clone(&column)).ok())
                    .filter(|expr| {
                        expr.data_type(physical_file_schema)
                            .is_ok_and(|data_type| data_type == *field.data_type())
                    });
                known.push(rewritten.is_some());
                ProjectionExpr::new(rewritten.unwrap_or(column), field.name())
            })
            .collect::<Vec<_>>();
        let ordering_mapping = known
            .iter()
            .all(|known| *known)
            .then(|| {
                ProjectionMapping::try_new(
                    exprs
                        .iter()
                        .map(|expr| (Arc::clone(&expr.expr), expr.alias.clone())),
                    physical_file_schema,
                )
                .ok()
            })
            .flatten();
        let is_identity = exprs.len() == physical_file_schema.fields().len()
            && exprs
                .iter()
                .zip(&known)
                .enumerate()
                .all(|(index, (e, known))| {
                    *known
                        && e.alias == *physical_file_schema.field(index).name()
                        && is_unchanged_column(&e.expr, index, physical_file_schema)
                });
        Self {
            logical_file_schema: Arc::clone(logical_file_schema),
            physical_file_schema: Arc::clone(physical_file_schema),
            exprs: ProjectionExprs::new(exprs),
            known,
            ordering_mapping,
            is_identity,
        }
    }

    /// The schema of the files this mapping applies to.
    pub fn physical_file_schema(&self) -> &SchemaRef {
        &self.physical_file_schema
    }

    /// Returns the statistics of the table columns, given the statistics of the
    /// stored columns.
    ///
    /// The number of rows does not change, because an adapter maps each stored
    /// row to one table row.
    pub fn map_statistics(&self, statistics: &Arc<Statistics>) -> Arc<Statistics> {
        if self.is_identity {
            return Arc::clone(statistics);
        }
        let Ok(mut mapped) = self.exprs.project_statistics_with_input_schema(
            Statistics::clone(statistics),
            &self.physical_file_schema,
            &self.logical_file_schema,
        ) else {
            return Arc::new(
                Statistics::new_unknown(&self.logical_file_schema)
                    .with_num_rows(statistics.num_rows),
            );
        };
        // The projection derives an exact size from the file columns alone. That is
        // not the size of the table rows, which also have the partition columns.
        mapped.total_byte_size = statistics.total_byte_size.to_inexact();
        for (column, known) in mapped.column_statistics.iter_mut().zip(&self.known) {
            if !known {
                *column = ColumnStatistics::new_unknown();
            }
        }
        Arc::new(mapped)
    }

    /// Returns the ordering of the table rows, given the ordering of the stored
    /// rows. Returns `None` if the table columns do not keep any of it.
    pub fn map_ordering(&self, ordering: &LexOrdering) -> Option<LexOrdering> {
        if self.is_identity {
            return Some(ordering.clone());
        }
        EquivalenceProperties::new_with_orderings(
            Arc::clone(&self.physical_file_schema),
            [ordering.clone()],
        )
        .project(
            self.ordering_mapping.as_ref()?,
            Arc::clone(&self.logical_file_schema),
        )
        .output_ordering()
    }
}

/// Whether `expr` returns the values of the stored column `index`. The default
/// adapter casts a column to its own type if only the nullability or the metadata
/// of the field differs.
fn is_unchanged_column(
    expr: &Arc<dyn PhysicalExpr>,
    index: usize,
    physical_file_schema: &SchemaRef,
) -> bool {
    let column = match expr.downcast_ref::<CastExpr>() {
        Some(cast)
            if cast.cast_type() == physical_file_schema.field(index).data_type() =>
        {
            cast.expr()
        }
        _ => expr,
    };
    column
        .downcast_ref::<Column>()
        .is_some_and(|column| column.index() == index)
}
