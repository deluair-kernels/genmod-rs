//! Error types for `genmod-core`.

use std::fmt;

/// Convenient result alias using [`GenmodError`].
pub type Result<T> = std::result::Result<T, GenmodError>;

/// Errors returned by statistical estimators, matrix routines, and parsers in `genmod-core`.
#[derive(Debug, Clone, PartialEq)]
pub enum GenmodError {
    /// Invalid user input or domain violation (e.g., negative counts, invalid link/family).
    InvalidInput(String),
    /// Matrix or vector dimension mismatch.
    DimensionMismatch(String),
    /// Singular or non-positive-definite matrix encountered where inversion was required.
    SingularMatrix(String),
    /// Numerical overflow, NaN, or non-finite value produced during computation.
    NumericalFailure(String),
    /// Iterative optimizer failed to converge within the iteration budget.
    ConvergenceFailure(String),
    /// JSON parsing error.
    JsonParseError(String),
}

impl fmt::Display for GenmodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
            Self::JsonParseError(msg) => write!(f, "json parse error: {msg}"),
        }
    }
}

impl std::error::Error for GenmodError {}
