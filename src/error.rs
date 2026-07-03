// SPDX-License-Identifier: GPL-3.0-or-later
use std::fmt::{Display, Formatter};

#[derive(Debug)]
pub enum Gfn2Error {
    Io(std::io::Error),
    Parse { line: usize, message: String },
    InvalidInput(String),
    MissingElement(u8),
    SingularCell,
}

pub type Result<T> = std::result::Result<T, Gfn2Error>;

impl From<std::io::Error> for Gfn2Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl Display for Gfn2Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Parse { line, message } => write!(f, "parse error at line {line}: {message}"),
            Self::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Self::MissingElement(z) => {
                write!(f, "no GFN2 parameter record for atomic number Z={z}")
            }
            Self::SingularCell => write!(f, "periodic cell is singular or numerically degenerate"),
        }
    }
}

impl std::error::Error for Gfn2Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}
