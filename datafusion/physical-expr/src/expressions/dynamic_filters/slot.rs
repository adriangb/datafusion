// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Positional parameter slot used inside a [`DynamicFilterPhysicalExpr`]'s
//! shared inner expression.

use std::fmt::Display;
use std::hash::Hash;
use std::sync::Arc;

use arrow::datatypes::{DataType, FieldRef, Schema};
use arrow::record_batch::RecordBatch;
use datafusion_common::{Result, internal_err};
use datafusion_expr::ColumnarValue;

use crate::PhysicalExpr;

/// Positional parameter placeholder inside a [`super::DynamicFilterPhysicalExpr`]'s
/// inner expression.
///
/// Each `DynamicFilterSlot(i)` stands for `children[i]` of whichever
/// `DynamicFilterPhysicalExpr` view instantiates the filter. Storing slots
/// instead of producer-schema column references keeps the shared inner
/// expression schema-independent across remappings and proto roundtrips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DynamicFilterSlot {
    index: usize,
}

impl DynamicFilterSlot {
    /// Create a slot referencing `children[index]`.
    pub fn new(index: usize) -> Self {
        Self { index }
    }

    /// Return the zero-based child index this slot references.
    pub fn index(&self) -> usize {
        self.index
    }

    #[cfg(feature = "proto")]
    /// Reconstruct a [`DynamicFilterSlot`] from a proto node.
    pub fn try_from_proto(
        node: &datafusion_proto_models::protobuf::PhysicalExprNode,
        _ctx: &datafusion_physical_expr_common::physical_expr::proto_decode::PhysicalExprDecodeCtx<'_>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        use datafusion_physical_expr_common::expect_expr_variant;
        use datafusion_proto_models::protobuf;

        let slot = expect_expr_variant!(
            node,
            protobuf::physical_expr_node::ExprType::DynamicFilterSlot,
            "DynamicFilterSlot",
        );
        let protobuf::PhysicalDynamicFilterSlotNode { index } = slot;

        Ok(Arc::new(Self::new(*index as usize)))
    }
}

impl Display for DynamicFilterSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "slot@{}", self.index)
    }
}

impl PhysicalExpr for DynamicFilterSlot {
    fn data_type(&self, input_schema: &Schema) -> Result<DataType> {
        Ok(self.return_field(input_schema)?.data_type().clone())
    }

    fn nullable(&self, input_schema: &Schema) -> Result<bool> {
        Ok(self.return_field(input_schema)?.is_nullable())
    }

    fn return_field(&self, input_schema: &Schema) -> Result<FieldRef> {
        input_schema
            .fields()
            .get(self.index)
            .cloned()
            .ok_or_else(|| {
                datafusion_common::internal_datafusion_err!(
                    "DynamicFilterSlot references index {} (zero-based) but slot schema only has {} fields",
                    self.index,
                    input_schema.fields().len()
                )
            })
    }

    fn evaluate(&self, _batch: &RecordBatch) -> Result<ColumnarValue> {
        internal_err!(
            "DynamicFilterSlot({}) cannot be evaluated directly; instantiate via DynamicFilterPhysicalExpr::current()",
            self.index
        )
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        Ok(self)
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Display::fmt(self, f)
    }

    #[cfg(feature = "proto")]
    fn try_to_proto(
        &self,
        _ctx: &datafusion_physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx<'_>,
    ) -> Result<Option<datafusion_proto_models::protobuf::PhysicalExprNode>> {
        use datafusion_proto_models::protobuf;

        let Self { index } = self;
        let index = u32::try_from(*index).map_err(|_| {
            datafusion_common::internal_datafusion_err!(
                "DynamicFilterSlot index {index} exceeds u32::MAX"
            )
        })?;

        Ok(Some(protobuf::PhysicalExprNode {
            expr_id: None,
            expr_type: Some(protobuf::physical_expr_node::ExprType::DynamicFilterSlot(
                protobuf::PhysicalDynamicFilterSlotNode { index },
            )),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;

    #[test]
    fn slot_schema_lookup_and_bounds() {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Utf8, true),
        ]);
        let slot0 = DynamicFilterSlot::new(0);
        let slot1 = DynamicFilterSlot::new(1);
        let oob = DynamicFilterSlot::new(2);

        assert_eq!(slot0.data_type(&schema).unwrap(), DataType::Int64);
        assert!(!slot0.nullable(&schema).unwrap());
        assert_eq!(slot1.data_type(&schema).unwrap(), DataType::Utf8);
        assert!(slot1.nullable(&schema).unwrap());
        assert!(oob.return_field(&schema).is_err());

        let batch = RecordBatch::new_empty(Arc::new(schema));
        assert!(slot0.evaluate(&batch).is_err());
    }

    #[cfg(feature = "proto")]
    #[test]
    fn slot_proto_roundtrip_and_type_check() {
        use crate::proto_test_util::{StubEncoder, UnreachableDecoder, column_node};
        use datafusion_common::DataFusionError;
        use datafusion_physical_expr_common::physical_expr::proto_decode::PhysicalExprDecodeCtx;
        use datafusion_physical_expr_common::physical_expr::proto_encode::PhysicalExprEncodeCtx;

        let slot = DynamicFilterSlot::new(4);
        let encoder = StubEncoder::ok();
        let encode_ctx = PhysicalExprEncodeCtx::new(&encoder);
        let node = slot
            .try_to_proto(&encode_ctx)
            .unwrap()
            .expect("DynamicFilterSlot should encode to Some(node)");

        let schema = Schema::empty();
        let decoder = UnreachableDecoder;
        let decode_ctx = PhysicalExprDecodeCtx::new(&schema, &decoder);
        let decoded = DynamicFilterSlot::try_from_proto(&node, &decode_ctx).unwrap();
        assert_eq!(
            decoded.downcast_ref::<DynamicFilterSlot>(),
            Some(&DynamicFilterSlot::new(4))
        );

        let err = DynamicFilterSlot::try_from_proto(&column_node("a"), &decode_ctx)
            .unwrap_err();
        assert!(
            matches!(err, DataFusionError::Internal(msg) if msg.contains("PhysicalExprNode is not a DynamicFilterSlot"))
        );
    }
}
