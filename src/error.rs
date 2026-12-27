pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("could not read system memory")]
    RamUnavailable,
    #[error("there is no GPU {index}, found {count}")]
    NoSuchGpu { index: u32, count: usize },
    #[error("unknown model '{name}', expected one of: {known}")]
    UnknownModel { name: String, known: String },
    #[error("unknown quantization '{name}', expected one of: {known}")]
    UnknownQuant { name: String, known: String },
    #[error("{0}")]
    InvalidInput(String),
    #[error("could not serialize the report: {0}")]
    Json(#[from] serde_json::Error),
}
