/// Extension of a `PartitionedFile` whose table format never changes the file,
/// such as an Iceberg data file.
///
/// A vector search that combines rows of its dataset with a cached index
/// checks after the read that the files did not change. The check costs one
/// metadata request per object, which this mark saves.
#[derive(Debug, Clone, Copy)]
pub struct ImmutableFile;
