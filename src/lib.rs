use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

fn check_same_shape(a: &[usize], b: &[usize]) -> Result<(), String> {
    if a != b {
        return Err(format!(
            "Shape uyusmazligi: {:?} ve {:?}",
            a, b
        ));
    }
    Ok(())
}

fn ew_add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x + y).collect()
}

fn ew_sub(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
}

fn ew_mul(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).collect()
}

#[pyclass]
#[derive(Clone, Debug)]
pub struct Tensor {
    #[pyo3(get)]
    pub data: Vec<f32>,
    #[pyo3(get)]
    pub shape: Vec<usize>,
    #[pyo3(get)]
    pub strides: Vec<usize>,
}

#[pymethods]
impl Tensor {
    #[new]
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> PyResult<Self> {
        let expected_len: usize = shape.iter().product();
        if data.len() != expected_len {
            return Err(PyValueError::new_err(format!(
                "Veri uzunlugu ({}) ile shape carpimi ({}) uyusmuyor",
                data.len(),
                expected_len
            )));
        }
        let strides = compute_strides(&shape);
        Ok(Tensor {
            data,
            shape,
            strides,
        })
    }

    #[staticmethod]
    pub fn zeros(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        let strides = compute_strides(&shape);
        Tensor {
            data: vec![0.0; len],
            shape,
            strides,
        }
    }

    #[staticmethod]
    pub fn ones(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        let strides = compute_strides(&shape);
        Tensor {
            data: vec![1.0; len],
            shape,
            strides,
        }
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn __repr__(&self) -> String {
        let preview: String = if self.data.len() > 8 {
            let head: Vec<String> = self.data.iter().take(4).map(|v| format!("{:.4}", v)).collect();
            format!("[{}, ... ({} elem)]", head.join(", "), self.data.len())
        } else {
            format!("{:?}", self.data)
        };
        format!(
            "rustorch.Tensor(data={}, shape={:?}, strides={:?})",
            preview, self.shape, self.strides
        )
    }

    pub fn add(&self, other: &Tensor) -> PyResult<Tensor> {
        check_same_shape(&self.shape, &other.shape).map_err(PyValueError::new_err)?;
        Ok(Tensor {
            data: ew_add(&self.data, &other.data),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
        })
    }

    pub fn sub(&self, other: &Tensor) -> PyResult<Tensor> {
        check_same_shape(&self.shape, &other.shape).map_err(PyValueError::new_err)?;
        Ok(Tensor {
            data: ew_sub(&self.data, &other.data),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
        })
    }

    pub fn mul(&self, other: &Tensor) -> PyResult<Tensor> {
        check_same_shape(&self.shape, &other.shape).map_err(PyValueError::new_err)?;
        Ok(Tensor {
            data: ew_mul(&self.data, &other.data),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
        })
    }

    pub fn __add__(&self, other: &Tensor) -> PyResult<Tensor> {
        self.add(other)
    }

    pub fn __sub__(&self, other: &Tensor) -> PyResult<Tensor> {
        self.sub(other)
    }

    pub fn __mul__(&self, other: &Tensor) -> PyResult<Tensor> {
        self.mul(other)
    }
}

#[pymodule]
fn rustorch(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tensor>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_strides() {
        assert_eq!(compute_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(compute_strides(&[5]), vec![1]);
        assert_eq!(compute_strides(&[]), Vec::<usize>::new());
    }

    #[test]
    fn test_elementwise_ops() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        assert_eq!(ew_add(&a, &b), vec![5.0, 7.0, 9.0]);
        assert_eq!(ew_sub(&b, &a), vec![3.0, 3.0, 3.0]);
        assert_eq!(ew_mul(&a, &b), vec![4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_shape_mismatch() {
        assert!(check_same_shape(&[2, 2], &[2, 3]).is_err());
        assert!(check_same_shape(&[2, 2], &[2, 2]).is_ok());
    }
}
