//! A predicate that removes rows of a Parquet scan by file position.
//!
//! A table format that deletes rows without rewriting files, such as Iceberg
//! with position deletes or deletion vectors, scans each file with two hidden
//! columns: a per-file ordinal, carried as a constant partition value, and the
//! Parquet row number, a DataFusion virtual column. [`ExcludedRowsExpr`] keeps
//! a row unless the bitmap of its file names its row number. DataFusion
//! evaluates it on the CPU in a `FilterExec` directly above the scan; native
//! lowering moves each file's bitmap onto the native source instead, which
//! removes the rows from every decoded chunk on the device. The contract is in
//! `website/docs/design/native-lowering.mdx#excluded-rows`.

use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

use arrow::{
    array::{Array, BooleanArray, Int64Array, UInt32Array},
    buffer::BooleanBuffer,
    datatypes::{DataType, Schema},
    record_batch::RecordBatch,
};
use datafusion::{
    common::{DataFusionError, Result as DataFusionResult, internal_err},
    logical_expr::ColumnarValue,
    physical_expr::PhysicalExpr,
};
use query_planning::source::ExcludedRows;
use roaring::RoaringTreemap;

/// Keeps the rows whose `(file, row)` pair no file bitmap names.
///
/// `file` evaluates to a `UInt32` ordinal into the bitmaps and `row` to the
/// `Int64` Parquet row number of the row in its file. An ordinal without a
/// bitmap keeps all its rows. The predicate never returns null.
#[derive(Debug, Clone)]
pub struct ExcludedRowsExpr {
    file: Arc<dyn PhysicalExpr>,
    row: Arc<dyn PhysicalExpr>,
    files: Arc<[Option<ExcludedRows>]>,
}

impl ExcludedRowsExpr {
    /// Builds the predicate over the file ordinal and row number columns.
    pub fn new(file: Arc<dyn PhysicalExpr>, row: Arc<dyn PhysicalExpr>, files: Arc<[Option<ExcludedRows>]>) -> Self {
        Self { file, row, files }
    }

    /// The expression of the file ordinal.
    pub fn file(&self) -> &Arc<dyn PhysicalExpr> {
        &self.file
    }

    /// The expression of the Parquet row number.
    pub fn row(&self) -> &Arc<dyn PhysicalExpr> {
        &self.row
    }

    /// The excluded rows of the file with `ordinal`, if it has any.
    pub fn excluded_rows(&self, ordinal: u32) -> Option<&ExcludedRows> {
        self.files.get(usize::try_from(ordinal).ok()?).and_then(Option::as_ref)
    }
}

impl fmt::Display for ExcludedRowsExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let files = self.files.iter().flatten().count();
        let rows = self.files.iter().flatten().map(ExcludedRows::row_count).sum::<u64>();
        write!(f, "excluded_rows({}, {}, files={files}, rows={rows})", self.file, self.row)
    }
}

impl PartialEq for ExcludedRowsExpr {
    fn eq(&self, other: &Self) -> bool {
        self.file.as_ref() == other.file.as_ref()
            && self.row.as_ref() == other.row.as_ref()
            && self.files == other.files
    }
}

impl Eq for ExcludedRowsExpr {}

impl Hash for ExcludedRowsExpr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.file.hash(state);
        self.row.hash(state);
        self.files.hash(state);
    }
}

impl PhysicalExpr for ExcludedRowsExpr {
    fn data_type(&self, _input_schema: &Schema) -> DataFusionResult<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _input_schema: &Schema) -> DataFusionResult<bool> {
        Ok(false)
    }

    fn evaluate(&self, batch: &RecordBatch) -> DataFusionResult<ColumnarValue> {
        let rows = batch.num_rows();
        let files = self.file.evaluate(batch)?.into_array(rows)?;
        let positions = self.row.evaluate(batch)?.into_array(rows)?;
        let (Some(files), Some(positions)) =
            (files.as_any().downcast_ref::<UInt32Array>(), positions.as_any().downcast_ref::<Int64Array>())
        else {
            return internal_err!("excluded_rows reads a UInt32 file ordinal and an Int64 row number");
        };
        if files.null_count() > 0 || positions.null_count() > 0 {
            return internal_err!("excluded_rows found a null file ordinal or row number");
        }
        let (files, positions) = (files.values(), positions.values());
        let mut keep = Vec::with_capacity(rows);
        // A scan batch comes from one file, so the ordinal forms one run.
        let mut start = 0;
        while start < rows {
            let ordinal = files[start];
            let end = files[start..].iter().position(|file| *file != ordinal).map_or(rows, |length| start + length);
            match self.excluded_rows(ordinal) {
                Some(excluded) => keep_unnamed(excluded.bitmap(), &positions[start..end], &mut keep)?,
                None => keep.resize(end, true),
            }
            start = end;
        }
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::new(BooleanBuffer::from(keep), None))))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.file, &self.row]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> DataFusionResult<Arc<dyn PhysicalExpr>> {
        let [file, row] = <[_; 2]>::try_from(children)
            .map_err(|_| DataFusionError::Internal("excluded_rows takes two children".to_string()))?;
        Ok(Arc::new(Self { file, row, files: Arc::clone(&self.files) }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "excluded_rows({}, {})", self.file, self.row)
    }
}

/// Appends whether each position is absent from `excluded`. A scan emits
/// ascending positions, so one forward pass over the bitmap visits only the
/// excluded rows inside the batch's span; a position below its predecessor
/// restarts the pass.
fn keep_unnamed(excluded: &RoaringTreemap, positions: &[i64], keep: &mut Vec<bool>) -> DataFusionResult<()> {
    let mut previous = None;
    let mut iter = excluded.iter();
    let mut next = None;
    for &position in positions {
        let position = u64::try_from(position)
            .map_err(|_| DataFusionError::Internal("excluded_rows found a negative row number".to_string()))?;
        if previous.is_none_or(|previous| position < previous) {
            iter = excluded.iter();
            iter.advance_to(position);
            next = iter.next();
        } else if next.is_some_and(|next| next < position) {
            iter.advance_to(position);
            next = iter.next();
        }
        previous = Some(position);
        keep.push(next != Some(position));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::{
        array::{Array, BooleanArray, Int64Array, UInt32Array},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    };
    use datafusion::{logical_expr::ColumnarValue, physical_expr::PhysicalExpr, physical_plan::expressions::Column};
    use query_planning::source::ExcludedRows;

    use super::ExcludedRowsExpr;

    fn evaluate(expr: &ExcludedRowsExpr, files: Vec<u32>, rows: Vec<i64>) -> Vec<bool> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("file", DataType::UInt32, false),
            Field::new("row", DataType::Int64, false),
        ]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(UInt32Array::from(files)), Arc::new(Int64Array::from(rows))])
                .unwrap();
        let ColumnarValue::Array(keep) = expr.evaluate(&batch).unwrap() else { panic!("an array") };
        let keep = keep.as_any().downcast_ref::<BooleanArray>().unwrap();
        assert_eq!(keep.null_count(), 0);
        keep.iter().map(Option::unwrap).collect()
    }

    /// Batches of a scan with row selection skip positions; restarts after a
    /// lower position; files without a bitmap keep every row.
    #[test]
    fn keeps_positions_the_file_bitmap_does_not_name() {
        let excluded = ExcludedRows::from_ranges([2..4, 10..11, (1 << 32)..(1 << 32) + 1]).unwrap();
        let expr = ExcludedRowsExpr::new(
            Arc::new(Column::new("file", 0)),
            Arc::new(Column::new("row", 1)),
            vec![None, Some(excluded)].into(),
        );
        assert_eq!(
            evaluate(&expr, vec![1; 7], vec![0, 3, 4, 9, 10, 1 << 32, (1 << 32) + 1]),
            [true, false, true, true, false, false, true]
        );
        assert_eq!(evaluate(&expr, vec![1; 3], vec![10, 2, 5]), [false, false, true]);
        assert_eq!(evaluate(&expr, vec![0, 0, 1, 7], vec![2, 3, 2, 2]), [true, true, false, true]);
    }
}
