// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Collecting statistics must not change query results, whatever expressions
//! the [`PhysicalExprAdapter`] uses to read a file.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch, StructArray, record_batch};
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, TimeUnit};
use datafusion::common::Result;
use datafusion::datasource::listing::{
    ListingTable, ListingTableConfig, ListingTableConfigExt,
};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode};
use datafusion_common::{ScalarValue, exec_err};
use datafusion_datasource::ListingTableUrl;
use datafusion_expr::Operator;
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::expressions::{BinaryExpr, Column, NegativeExpr, lit};
use datafusion_physical_expr_adapter::{
    DefaultPhysicalExprAdapterFactory, PhysicalExprAdapter, PhysicalExprAdapterFactory,
};
use datafusion_physical_plan::displayable;
use object_store::{ObjectStore, ObjectStoreExt, memory::InMemory, path::Path};
use parquet::arrow::ArrowWriter;
use parquet::file::metadata::SortingColumn;
use parquet::file::properties::WriterProperties;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Adapter {
    /// No factory is set on the table.
    Unset,
    Default,
    /// Reads missing string columns as `'b'`.
    FillMissing,
    /// Reads `x` as `x + 1`.
    AddOne,
    /// Reads `x` as `-x`.
    Negate,
    /// Reads column `a` from the stored column `b`, and the reverse.
    Swap,
    /// Reads column `renamed` from the stored column `a`.
    Rename,
    /// Fails for the column `bad`.
    Fail,
}

#[derive(Debug)]
struct TestAdapter {
    kind: Adapter,
    physical: SchemaRef,
    default: Arc<dyn PhysicalExprAdapter>,
}

impl PhysicalExprAdapterFactory for Adapter {
    fn create(
        &self,
        logical: SchemaRef,
        physical: SchemaRef,
    ) -> Result<Arc<dyn PhysicalExprAdapter>> {
        let default =
            DefaultPhysicalExprAdapterFactory.create(logical, Arc::clone(&physical))?;
        Ok(Arc::new(TestAdapter {
            kind: *self,
            physical,
            default,
        }))
    }
}

impl PhysicalExprAdapter for TestAdapter {
    fn rewrite(&self, expr: Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        let before = |e: Arc<dyn PhysicalExpr>| {
            let Some(name) = e.downcast_ref::<Column>().map(Column::name) else {
                return Ok(Transformed::no(e));
            };
            Ok(match (self.kind, name) {
                (Adapter::FillMissing, name) if self.physical.index_of(name).is_err() => {
                    Transformed::yes(lit("b"))
                }
                (Adapter::Swap, "a") => Transformed::yes(Arc::new(Column::new("b", 1))),
                (Adapter::Swap, "b") => Transformed::yes(Arc::new(Column::new("a", 0))),
                (Adapter::Rename, "renamed") => {
                    Transformed::yes(Arc::new(Column::new("a", 0)))
                }
                (Adapter::Fail, "bad") => return exec_err!("cannot read bad"),
                _ => Transformed::no(e),
            })
        };
        let after = |e: Arc<dyn PhysicalExpr>| {
            if !e.is::<Column>() {
                return Ok(Transformed::no(e));
            }
            Ok(match self.kind {
                Adapter::AddOne => Transformed::yes(Arc::new(BinaryExpr::new(
                    e,
                    Operator::Plus,
                    lit(1i64),
                )) as _),
                Adapter::Negate => Transformed::yes(Arc::new(NegativeExpr::new(e)) as _),
                _ => Transformed::no(e),
            })
        };
        let expr = expr.transform_up(before).data()?;
        self.default.rewrite(expr)?.transform_up(after).data()
    }
}

/// Files under one path, with the Parquet leaf columns they are sorted by.
struct Files {
    store: Arc<dyn ObjectStore>,
}

impl Files {
    async fn new(files: Vec<RecordBatch>, sorted_by: &[i32]) -> Self {
        let sorting = sorted_by
            .iter()
            .map(|column_idx| SortingColumn {
                column_idx: *column_idx,
                descending: false,
                nulls_first: false,
            })
            .collect::<Vec<_>>();
        let store = Arc::new(InMemory::new()) as Arc<dyn ObjectStore>;
        for (i, batch) in files.into_iter().enumerate() {
            let properties = WriterProperties::builder()
                .set_sorting_columns((!sorting.is_empty()).then(|| sorting.clone()))
                .build();
            let mut out = vec![];
            let mut writer =
                ArrowWriter::try_new(&mut out, batch.schema(), Some(properties)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            store
                .put(&Path::from(format!("{i}.parquet")), out.into())
                .await
                .unwrap();
        }
        Self { store }
    }

    fn context(&self, collect_statistics: bool) -> SessionContext {
        let config = SessionConfig::new()
            .with_target_partitions(1)
            .with_collect_statistics(collect_statistics);
        let ctx = SessionContext::new_with_config(config);
        let url = ListingTableUrl::parse("memory:///").unwrap();
        // Row group pruning hides wrong file statistics or repeats their effect.
        ctx.state_ref()
            .write()
            .config_mut()
            .options_mut()
            .execution
            .parquet
            .pruning = false;
        ctx.register_object_store(url.object_store().as_ref(), Arc::clone(&self.store));
        ctx
    }
}

/// Registers the files as `name`. All tables of `ctx` share the statistics cache.
async fn register(
    ctx: &SessionContext,
    name: &str,
    adapter: Adapter,
    fields: &[(&str, DataType)],
) {
    let schema = Schema::new(
        fields
            .iter()
            .map(|(name, data_type)| Field::new(*name, data_type.clone(), true))
            .collect::<Vec<_>>(),
    );
    let mut config =
        ListingTableConfig::new(ListingTableUrl::parse("memory:///").unwrap())
            .infer_options(&ctx.state())
            .await
            .unwrap()
            .with_schema(Arc::new(schema));
    if adapter != Adapter::Unset {
        config = config.with_expr_adapter_factory(Arc::new(adapter));
    }
    let table = ListingTable::try_new(config)
        .unwrap()
        .with_cache(ctx.runtime_env().cache_manager.get_file_statistic_cache());
    ctx.register_table(name, Arc::new(table)).unwrap();
}

async fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
    let batches = match ctx.sql(sql).await.unwrap().collect().await {
        Ok(batches) => batches,
        Err(e) => return vec![format!("error: {}", e.strip_backtrace())],
    };
    batches
        .iter()
        .flat_map(|batch| {
            (0..batch.num_rows()).map(|row| {
                batch
                    .columns()
                    .iter()
                    .map(|c| ScalarValue::try_from_array(c, row).unwrap().to_string())
                    .collect::<Vec<_>>()
                    .join("|")
            })
        })
        .collect()
}

async fn plan(ctx: &SessionContext, sql: &str) -> String {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    displayable(plan.as_ref()).indent(false).to_string()
}

/// Runs each query without statistics, then with a cold and a warm cache.
async fn assert_statistics_keep_results(
    files: &Files,
    adapter: Adapter,
    fields: &[(&str, DataType)],
    queries: &[&str],
) {
    let without = files.context(false);
    register(&without, "t", adapter, fields).await;
    let mut wrong = vec![];
    for sql in queries {
        let expected = rows(&without, sql).await;
        let with = files.context(true);
        register(&with, "t", adapter, fields).await;
        for cache in ["cold", "warm"] {
            let actual = rows(&with, sql).await;
            if actual != expected {
                wrong.push(format!(
                    "{adapter:?} {cache} {sql}\n  expected {expected:?}\n  actual   {actual:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

const X_QUERIES: &[&str] = &[
    "SELECT x FROM t ORDER BY x",
    "SELECT x FROM t ORDER BY x DESC",
    "SELECT x FROM t ORDER BY x LIMIT 1",
    "SELECT min(x), max(x), count(x), count(*) FROM t",
    "SELECT max(x) FROM t",
    "SELECT count(*) FROM t WHERE x IS NULL",
    "SELECT x, count(*) FROM t GROUP BY x ORDER BY x",
];

#[tokio::test]
async fn missing_column() {
    let files = Files::new(
        vec![record_batch!(("c1", Int64, [10, 20, 30])).unwrap()],
        &[0],
    )
    .await;
    let fields = [("c1", DataType::Int64), ("c2", DataType::Utf8)];
    for adapter in [Adapter::Unset, Adapter::Default, Adapter::FillMissing] {
        assert_statistics_keep_results(
            &files,
            adapter,
            &fields,
            &[
                "SELECT c1, c2 FROM t ORDER BY c1",
                "SELECT c1 FROM t WHERE c2 = 'b' ORDER BY c1",
                "SELECT c1 FROM t WHERE c2 = 'z'",
                "SELECT c1 FROM t WHERE c2 IS NULL ORDER BY c1",
                "SELECT count(c2), min(c2), max(c2), max(c1), count(*) FROM t",
                "SELECT c1, c2 FROM t ORDER BY c2, c1 DESC",
            ],
        )
        .await;
    }
}

/// One file has the column and the other does not.
#[tokio::test]
async fn files_with_different_schemas() {
    let files = Files::new(
        vec![
            record_batch!(("c1", Int64, [1, 2])).unwrap(),
            record_batch!(("c2", Utf8, ["a", "c"]), ("c1", Int32, [3, 4])).unwrap(),
        ],
        &[],
    )
    .await;
    let fields = [("c1", DataType::Int64), ("c2", DataType::Utf8)];
    for adapter in [Adapter::Unset, Adapter::FillMissing] {
        assert_statistics_keep_results(
            &files,
            adapter,
            &fields,
            &[
                "SELECT c1, c2 FROM t ORDER BY c1",
                "SELECT c1 FROM t WHERE c2 = 'b' ORDER BY c1",
                "SELECT c1 FROM t WHERE c2 = 'c' ORDER BY c1",
                "SELECT count(c2), min(c2), max(c2), min(c1), max(c1) FROM t",
                "SELECT c2, c1 FROM t ORDER BY c2, c1",
                "SELECT c1 FROM t WHERE c1 > 2 ORDER BY c1",
            ],
        )
        .await;
    }
}

#[tokio::test]
async fn adapter_changes_values() {
    let fields = [("x", DataType::Int64)];
    let constant =
        Files::new(vec![record_batch!(("x", Int64, [1, 1])).unwrap()], &[0]).await;
    let sorted =
        Files::new(vec![record_batch!(("x", Int64, [1, 2, 3])).unwrap()], &[0]).await;
    let queries = [
        X_QUERIES,
        &[
            "SELECT x FROM t WHERE x = 2",
            "SELECT x FROM t WHERE x = -2",
        ],
    ]
    .concat();
    for adapter in [Adapter::Unset, Adapter::AddOne, Adapter::Negate] {
        for files in [&constant, &sorted] {
            assert_statistics_keep_results(files, adapter, &fields, &queries).await;
        }
    }
}

/// The table type orders or compares values differently from the file type.
#[tokio::test]
async fn column_type_changes() {
    let date = DataType::Date32;
    let timestamp = record_batch!((
        "x",
        Int64,
        [
            1_704_070_800_000_000,
            1_704_074_400_000_000,
            1_704_157_200_000_000
        ]
    ))
    .unwrap();
    let timestamp = RecordBatch::try_from_iter([(
        "x",
        arrow::compute::cast(
            timestamp.column(0),
            &DataType::Timestamp(TimeUnit::Microsecond, None),
        )
        .unwrap(),
    )])
    .unwrap();
    for (batch, data_type, filter) in [
        (
            record_batch!(("x", Int64, [2, 10])).unwrap(),
            DataType::Utf8,
            "'10'",
        ),
        (
            record_batch!(("x", Int64, [2, 10])).unwrap(),
            DataType::Int32,
            "10",
        ),
        (
            record_batch!(("x", Int32, [Some(2), Some(10), None])).unwrap(),
            DataType::Int64,
            "10",
        ),
        (
            record_batch!(("x", Utf8, ["10", "2"])).unwrap(),
            DataType::Int64,
            "10",
        ),
        (
            record_batch!(("x", Utf8, ["a", "b"])).unwrap(),
            DataType::Utf8View,
            "'b'",
        ),
        (
            record_batch!(("x", Float64, [1.2, 1.7, 2.5])).unwrap(),
            DataType::Int64,
            "1",
        ),
        (timestamp, date, "DATE '2024-01-01'"),
    ] {
        let files = Files::new(vec![batch], &[0]).await;
        let filter = format!("SELECT x FROM t WHERE x = {filter}");
        let queries = [X_QUERIES, &[filter.as_str()]].concat();
        assert_statistics_keep_results(
            &files,
            Adapter::Unset,
            &[("x", data_type)],
            &queries,
        )
        .await;
    }
}

/// A cast can merge distinct values, so the next sort key is no longer ordered.
#[tokio::test]
async fn lossy_cast_of_leading_sort_key() {
    let files = Files::new(
        vec![record_batch!(("a", Float64, [1.2, 1.7]), ("b", Int64, [2, 1])).unwrap()],
        &[0, 1],
    )
    .await;
    assert_statistics_keep_results(
        &files,
        Adapter::Unset,
        &[("a", DataType::Int64), ("b", DataType::Int64)],
        &[
            "SELECT a, b FROM t ORDER BY a, b",
            "SELECT b FROM t ORDER BY b",
        ],
    )
    .await;
}

/// Several sorted files can only be concatenated if their mapped ranges are in order.
#[tokio::test]
async fn sorted_files() {
    let files = Files::new(
        vec![
            record_batch!(("x", Int64, [1, 2])).unwrap(),
            record_batch!(("x", Int32, [5, 10])).unwrap(),
            record_batch!(("x", Int64, [20, 100])).unwrap(),
        ],
        &[0],
    )
    .await;
    for (adapter, data_type) in [
        (Adapter::Unset, DataType::Int64),
        (Adapter::Negate, DataType::Int64),
        (Adapter::Unset, DataType::Utf8),
    ] {
        assert_statistics_keep_results(&files, adapter, &[("x", data_type)], X_QUERIES)
            .await;
    }
}

/// The table does not have the first sorting column of the file.
#[tokio::test]
async fn leading_sort_key_not_in_table() {
    let files = Files::new(
        vec![record_batch!(("a", Int64, [1, 2]), ("b", Int64, [2, 1])).unwrap()],
        &[0, 1],
    )
    .await;
    assert_statistics_keep_results(
        &files,
        Adapter::Unset,
        &[("b", DataType::Int64)],
        &["SELECT b FROM t ORDER BY b", "SELECT min(b), max(b) FROM t"],
    )
    .await;
}

#[tokio::test]
async fn nested_columns() {
    let a: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
    let b: ArrayRef = Arc::new(Int64Array::from(vec![2, 1]));
    let inner = Fields::from(vec![Field::new("a", DataType::Int64, true)]);
    let s: ArrayRef = Arc::new(StructArray::new(inner, vec![a], None));
    // The file is sorted by the leaf `s.a`, which has the name of a root column.
    let files = Files::new(
        vec![RecordBatch::try_from_iter([("s", s), ("a", b)]).unwrap()],
        &[0],
    )
    .await;
    let with_new_child = DataType::Struct(Fields::from(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("new", DataType::Int64, true),
    ]));
    assert_statistics_keep_results(
        &files,
        Adapter::Unset,
        &[("s", with_new_child), ("a", DataType::Int64)],
        &[
            "SELECT a FROM t ORDER BY a",
            "SELECT s, a FROM t ORDER BY a",
            "SELECT s['a'], s['new'] FROM t ORDER BY s['a']",
            "SELECT count(s), count(*) FROM t",
            "SELECT a FROM t WHERE s IS NULL",
            "SELECT a FROM t WHERE s['a'] = 2",
            "SELECT a FROM t WHERE s['new'] IS NULL ORDER BY a",
        ],
    )
    .await;
}

#[tokio::test]
async fn failing_column_does_not_affect_others() {
    let files = Files::new(
        vec![record_batch!(("x", Int64, [1, 2]), ("bad", Int64, [5, 5])).unwrap()],
        &[0],
    )
    .await;
    let fields = [("x", DataType::Int64), ("bad", DataType::Int64)];
    assert_statistics_keep_results(
        &files,
        Adapter::Fail,
        &fields,
        &[
            "SELECT x FROM t ORDER BY x",
            "SELECT max(x), count(*) FROM t",
            "SELECT max(bad) FROM t",
        ],
    )
    .await;
}

/// The cache entry of a file must not depend on the adapter that created it.
#[tokio::test]
async fn adapters_share_cached_file_statistics() {
    let files = Files::new(
        vec![record_batch!(("a", Int64, [1, 2]), ("b", Int64, [7, 7])).unwrap()],
        &[0],
    )
    .await;
    let fields = [("a", DataType::Int64), ("b", DataType::Int64)];
    let ctx = files.context(true);
    register(&ctx, "plain", Adapter::Unset, &fields).await;
    register(&ctx, "swapped", Adapter::Swap, &fields).await;
    register(&ctx, "plus_one", Adapter::AddOne, &fields).await;
    let query = |table: &str| format!("SELECT a, b FROM {table} ORDER BY a DESC, b DESC");
    for _ in 0..2 {
        assert_eq!(rows(&ctx, &query("plain")).await, ["2|7", "1|7"]);
        assert_eq!(rows(&ctx, &query("swapped")).await, ["7|2", "7|1"]);
        assert_eq!(rows(&ctx, &query("plus_one")).await, ["3|8", "2|8"]);
    }
    let cache = ctx
        .runtime_env()
        .cache_manager
        .get_file_statistic_cache()
        .unwrap();
    let entries = cache.list_entries();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries.values().map(|entry| entry.hits).sum::<usize>(), 5);
}

/// Statistics stay useful with a custom adapter: they answer aggregates, prune
/// files and avoid sorts.
#[tokio::test]
async fn mapped_statistics_are_used() {
    let files = Files::new(
        vec![record_batch!(("a", Int64, [1, 2]), ("b", Int64, [7, 9])).unwrap()],
        &[1],
    )
    .await;
    let fields = [("a", DataType::Int64), ("b", DataType::Int64)];
    let ctx = files.context(true);
    register(&ctx, "t", Adapter::Swap, &fields).await;

    let sql = "SELECT max(a), count(b) FROM t";
    assert_eq!(rows(&ctx, sql).await, ["9|2"]);
    assert!(!plan(&ctx, sql).await.contains("DataSourceExec"));

    let sql = "SELECT a FROM t ORDER BY a";
    assert_eq!(rows(&ctx, sql).await, ["7", "9"]);
    assert!(!plan(&ctx, sql).await.contains("SortExec"));

    let sql = "SELECT a FROM t WHERE a < 5";
    assert!(rows(&ctx, sql).await.is_empty());
    assert!(!plan(&ctx, sql).await.contains("DataSourceExec"));
}

/// A column with another name in the file keeps its ordering.
#[tokio::test]
async fn renamed_column_keeps_ordering() {
    let files =
        Files::new(vec![record_batch!(("a", Int64, [1, 2])).unwrap()], &[0]).await;
    let ctx = files.context(true);
    register(&ctx, "t", Adapter::Rename, &[("renamed", DataType::Int64)]).await;
    let sql = "SELECT renamed FROM t ORDER BY renamed";
    assert_eq!(rows(&ctx, sql).await, ["1", "2"]);
    assert!(!plan(&ctx, sql).await.contains("SortExec"));
}
