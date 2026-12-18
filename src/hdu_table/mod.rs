// TableHDU module: BINTABLE extension HDU.
//
// Split across single-responsibility files; this mod.rs only wires
// them together and re-exports the external surface (the items
// imported by `crate::fits`, `crate::hdu_image_compressed`, and
// `crate::lib`).
//
// See the per-file headers for what each chunk owns.

mod columns;
mod edit;
mod hdu;
mod iter;
mod read;
mod repack;
mod setitem;
mod write_fixed;
mod write_setup;
mod write_vla;

pub(crate) use columns::{
    bytes_per_element, byteswap_unit, parse_columns, scaling_kind, Column,
    ScalingKind,
};
pub(crate) use hdu::{
    classify_table_key, ColumnSubset, SingleColumnSubset, TableHDU, TableKey,
};
pub(crate) use iter::{make_table_iter, TableIter};
pub(crate) use setitem::{
    classify_setitem_key, coerce_to_len1_record, convert_to_column_dtype,
    try_extract_column_name, SetItemKey,
};
pub(crate) use read::{
    build_numpy_dtype, build_var_cell_value, convert_column_cell,
    field_dtype_and_shape, numpy_field_layout, read_descriptor,
    read_rows_maybe_scalar, resolve_columns, resolve_rows,
};
pub(crate) use repack::{
    compact_heap, finish_heap_repack, read_main_table,
    require_default_theap, HeapMove,
};
pub(crate) use write_fixed::{
    apply_transform_cell, pcount_after_write, set_pcount_in_cards,
};
pub(crate) use write_setup::{
    column_expected_shape, column_transform, normalize_and_build_table_header,
    BitColumnsSpec, WriteTransform,
};
pub(crate) use write_vla::{
    extract_per_column_inputs, plan_vla_heap_layout, serialize_vla_cell,
    validate_vla_cell, write_descriptor, VlaCellPlan,
};
