//! Dense linear algebra routines on contiguous row-major `f64` matrices.

use crate::error::{GenmodError, Result};

/// Contiguous row-major `f64` matrix (`rows x cols`).
#[derive(Debug, Clone, PartialEq)]
pub struct Mat {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Row-major elements (`rows * cols`).
    pub data: Vec<f64>,
}

impl Mat {
    /// Creates a zero-initialized `rows x cols` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Creates a matrix from a flat row-major vector after checking dimensions.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(GenmodError::DimensionMismatch(format!(
                "expected {} elements for {rows}x{cols} matrix, got {}",
                rows * cols,
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a matrix from nested row slices.
    pub fn from_rows(rows_data: &[Vec<f64>]) -> Result<Self> {
        let rows = rows_data.len();
        if rows == 0 {
            return Err(GenmodError::InvalidInput("empty matrix".to_string()));
        }
        let cols = rows_data[0].len();
        if cols == 0 {
            return Err(GenmodError::InvalidInput(
                "matrix has zero columns".to_string(),
            ));
        }
        let mut data = Vec::with_capacity(rows * cols);
        for (r_idx, row) in rows_data.iter().enumerate() {
            if row.len() != cols {
                return Err(GenmodError::DimensionMismatch(format!(
                    "row {r_idx} has {} columns, expected {cols}",
                    row.len()
                )));
            }
            data.extend_from_slice(row);
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns element `(r, c)`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Sets element `(r, c)`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    /// Adds `delta` to element `(r, c)`.
    #[inline]
    pub fn add_assign(&mut self, r: usize, c: usize, delta: f64) {
        self.data[r * self.cols + c] += delta;
    }

    /// Returns a slice of row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Returns the transpose `self^T`.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let row_off = r * self.cols;
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[row_off + c];
            }
        }
        out
    }

    /// Matrix-vector product `self * x`.
    pub fn mul_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(GenmodError::DimensionMismatch(format!(
                "mat-vec mismatch: {} cols vs vec len {}",
                self.cols,
                x.len()
            )));
        }
        let mut y = vec![0.0; self.rows];
        for (r, yr) in y.iter_mut().enumerate() {
            let row = self.row(r);
            let mut acc = 0.0;
            for c in 0..self.cols {
                acc += row[c] * x[c];
            }
            *yr = acc;
        }
        Ok(y)
    }

    /// Matrix-matrix product `self * rhs`.
    pub fn mul_mat(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(GenmodError::DimensionMismatch(format!(
                "mat-mat mismatch: {}x{} * {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            let a_row = self.row(i);
            let c_off = i * rhs.cols;
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = rhs.row(k);
                for (j, &bkj) in b_row.iter().enumerate() {
                    out.data[c_off + j] += aik * bkj;
                }
            }
        }
        Ok(out)
    }

    /// Computes `X^T * diag(w) * X`.
    pub fn xtwx(&self, w: &[f64]) -> Result<Self> {
        if w.len() != self.rows {
            return Err(GenmodError::DimensionMismatch(format!(
                "weight len {} != rows {}",
                w.len(),
                self.rows
            )));
        }
        let p = self.cols;
        let mut out = Self::zeros(p, p);
        for (i, &wi) in w.iter().enumerate() {
            if wi == 0.0 {
                continue;
            }
            let row = self.row(i);
            for j in 0..p {
                let w_xij = wi * row[j];
                let out_off = j * p;
                for (k, &xik) in row.iter().enumerate().skip(j) {
                    out.data[out_off + k] += w_xij * xik;
                }
            }
        }
        for j in 0..p {
            for k in (j + 1)..p {
                out.data[k * p + j] = out.data[j * p + k];
            }
        }
        Ok(out)
    }

    /// Converts matrix to nested `Vec<Vec<f64>>`.
    pub fn to_nested(&self) -> Vec<Vec<f64>> {
        (0..self.rows).map(|r| self.row(r).to_vec()).collect()
    }

    /// Extracts a new matrix containing only the specified column indices.
    pub fn select_columns(&self, cols: &[usize]) -> Self {
        let new_p = cols.len();
        let mut data = Vec::with_capacity(self.rows * new_p);
        for r in 0..self.rows {
            let row = self.row(r);
            for &c in cols {
                data.push(row[c]);
            }
        }
        Self {
            rows: self.rows,
            cols: new_p,
            data,
        }
    }
}

/// Computes the symmetric quadratic form `x^T * A * x` with zero heap allocations.
#[inline]
pub fn quad_form_sym(a: &Mat, x: &[f64]) -> f64 {
    let p = a.cols;
    let data = &a.data;
    let x = &x[..p];
    let mut total = 0.0;
    for (i, (&xi, row)) in x.iter().zip(data.chunks_exact(p)).enumerate() {
        let mut off_diag = 0.0;
        for (&aij, &xj) in row[i + 1..].iter().zip(&x[i + 1..]) {
            off_diag += aij * xj;
        }
        total += xi * (row[i] * xi + 2.0 * off_diag);
    }
    total
}

/// Identifies a maximal linearly independent column subset in left-to-right column order
/// via sequential Householder QR (matching SAS `PROC GENMOD` / R `stats::glm` aliasing,
/// which preserves earlier columns such as the intercept and aliases redundant trailing columns).
///
/// Returns `(active_columns_sorted, aliased_mask)` where `active_columns_sorted.len() == rank`.
pub fn rank_revealing_columns(x: &Mat, rel_tol: f64) -> Result<(Vec<usize>, Vec<bool>)> {
    let n = x.rows;
    let p = x.cols;
    if n == 0 || p == 0 {
        return Err(GenmodError::InvalidInput("empty design matrix".to_string()));
    }

    // Store column-major copy: col j is at [j*n .. (j+1)*n]
    let mut cols_buf = vec![0.0; n * p];
    let mut orig_norms = vec![0.0; p];
    for r in 0..n {
        let row = x.row(r);
        for c in 0..p {
            let v = row[c];
            cols_buf[c * n + r] = v;
            orig_norms[c] += v * v;
        }
    }
    for norm in &mut orig_norms {
        *norm = norm.sqrt();
    }

    // Accepted Householder basis vectors (each stored with its starting row k and beta = 2 / ||v||^2)
    let mut basis_vecs: Vec<(usize, f64, Vec<f64>)> = Vec::with_capacity(p.min(n));
    let mut active = Vec::with_capacity(p.min(n));
    let mut aliased = vec![true; p];
    let scale_factor = (n.max(p) as f64).sqrt();

    for j in 0..p {
        let orig_n = orig_norms[j];
        if !orig_n.is_finite() || orig_n <= 1e-15 {
            continue;
        }
        let col = &mut cols_buf[j * n..(j + 1) * n];

        // Apply all previously accepted Householder reflectors to column j
        for (k, beta_h, v) in &basis_vecs {
            let mut dot_vj = 0.0;
            for (offset, &vk) in v.iter().enumerate() {
                dot_vj += vk * col[*k + offset];
            }
            let s = *beta_h * dot_vj;
            for (offset, &vk) in v.iter().enumerate() {
                col[*k + offset] -= s * vk;
            }
        }

        let k = basis_vecs.len();
        if k >= n {
            break;
        }
        let mut rem_sq = 0.0;
        for &val in &col[k..n] {
            rem_sq += val * val;
        }
        let rem_norm = rem_sq.sqrt();
        if !rem_norm.is_finite() || rem_norm <= rel_tol * scale_factor * orig_n {
            // Linearly dependent on earlier columns -> alias column j
            continue;
        }

        // Accept column j and build its Householder reflector on rows k..n
        active.push(j);
        aliased[j] = false;

        let x0 = col[k];
        let alpha = if x0 >= 0.0 { -rem_norm } else { rem_norm };
        let mut v = Vec::with_capacity(n - k);
        let v0 = x0 - alpha;
        v.push(v0);
        let mut v_norm_sq = v0 * v0;
        for &val in &col[(k + 1)..n] {
            v.push(val);
            v_norm_sq += val * val;
        }
        if v_norm_sq > 1e-30 {
            basis_vecs.push((k, 2.0 / v_norm_sq, v));
        }
    }

    Ok((active, aliased))
}

/// Dot product of two slices.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Cholesky decomposition `A = L * L^T` for a symmetric positive-definite `n x n` matrix.
pub fn cholesky(a: &Mat) -> Result<Mat> {
    if a.rows != a.cols {
        return Err(GenmodError::DimensionMismatch(
            "cholesky requires square matrix".to_string(),
        ));
    }
    let n = a.rows;
    let mut l = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l.get(i, k) * l.get(j, k);
            }
            if i == j {
                let diag = a.get(i, i) - sum;
                if !diag.is_finite() || diag <= 1e-12 * a.get(i, i).abs().max(1.0) {
                    return Err(GenmodError::SingularMatrix(format!(
                        "matrix is not positive definite at pivot {i} (diag={diag})"
                    )));
                }
                l.set(i, j, diag.sqrt());
            } else {
                let ljj = l.get(j, j);
                l.set(i, j, (a.get(i, j) - sum) / ljj);
            }
        }
    }
    Ok(l)
}

/// Solves `L * L^T * x = b` given lower Cholesky factor `L`.
pub fn cholesky_solve_vec(l: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    let n = l.rows;
    if b.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "cholesky_solve_vec length mismatch".to_string(),
        ));
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        let row = l.row(i);
        for k in 0..i {
            s -= row[k] * y[k];
        }
        y[i] = s / row[i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for (k, &xk) in x.iter().enumerate().skip(i + 1) {
            s -= l.get(k, i) * xk;
        }
        x[i] = s / l.get(i, i);
    }
    Ok(x)
}

/// Solves `A * x = b` for symmetric positive-definite `A` via Cholesky.
pub fn spd_solve_vec(a: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    let l = cholesky(a)?;
    cholesky_solve_vec(&l, b)
}

/// Computes `log(|A|)` and `A^-1` for symmetric positive-definite `A`.
pub fn spd_inv_and_logdet(a: &Mat) -> Result<(Mat, f64)> {
    let l = cholesky(a)?;
    let n = a.rows;
    let mut logdet = 0.0;
    for i in 0..n {
        logdet += 2.0 * l.get(i, i).ln();
    }
    let mut inv = Mat::zeros(n, n);
    let mut rhs = vec![0.0; n];
    for col in 0..n {
        rhs.fill(0.0);
        rhs[col] = 1.0;
        let x = cholesky_solve_vec(&l, &rhs)?;
        for (row, &val) in x.iter().enumerate() {
            inv.set(row, col, val);
        }
    }
    Ok((inv, logdet))
}

/// Solves general `n x n` linear system `A * x = b` via Gaussian elimination with partial pivoting.
pub fn lu_solve_vec(a: &Mat, b: &[f64]) -> Result<Vec<f64>> {
    if a.rows != a.cols {
        return Err(GenmodError::DimensionMismatch(
            "lu_solve_vec requires square matrix".to_string(),
        ));
    }
    let n = a.rows;
    if b.len() != n {
        return Err(GenmodError::DimensionMismatch(
            "lu_solve_vec rhs mismatch".to_string(),
        ));
    }
    let mut mat = a.data.clone();
    let mut rhs = b.to_vec();

    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = mat[k * n + k].abs();
        for r in (k + 1)..n {
            let v = mat[r * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = r;
            }
        }
        if !max_val.is_finite() || max_val <= 1e-14 {
            return Err(GenmodError::SingularMatrix(format!(
                "singular matrix in LU at column {k} (pivot={max_val})"
            )));
        }
        if piv_row != k {
            for c in k..n {
                mat.swap(k * n + c, piv_row * n + c);
            }
            rhs.swap(k, piv_row);
        }
        let piv = mat[k * n + k];
        for r in (k + 1)..n {
            let factor = mat[r * n + k] / piv;
            if factor == 0.0 {
                continue;
            }
            mat[r * n + k] = 0.0;
            for c in (k + 1)..n {
                mat[r * n + c] -= factor * mat[k * n + c];
            }
            rhs[r] -= factor * rhs[k];
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for c in (i + 1)..n {
            s -= mat[i * n + c] * x[c];
        }
        x[i] = s / mat[i * n + i];
    }
    Ok(x)
}

/// Computes inverse of a general `n x n` matrix via partial-pivoted LU.
pub fn lu_inv(a: &Mat) -> Result<Mat> {
    if a.rows != a.cols {
        return Err(GenmodError::DimensionMismatch(
            "lu_inv requires square matrix".to_string(),
        ));
    }
    let n = a.rows;
    let mut mat = a.data.clone();
    let mut inv = Mat::identity(n).data;

    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = mat[k * n + k].abs();
        for r in (k + 1)..n {
            let v = mat[r * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = r;
            }
        }
        if !max_val.is_finite() || max_val <= 1e-14 {
            return Err(GenmodError::SingularMatrix(format!(
                "singular matrix in lu_inv at column {k}"
            )));
        }
        if piv_row != k {
            for c in 0..n {
                mat.swap(k * n + c, piv_row * n + c);
                inv.swap(k * n + c, piv_row * n + c);
            }
        }
        let piv = mat[k * n + k];
        for c in 0..n {
            mat[k * n + c] /= piv;
            inv[k * n + c] /= piv;
        }
        for r in 0..n {
            if r == k {
                continue;
            }
            let factor = mat[r * n + k];
            if factor == 0.0 {
                continue;
            }
            for c in 0..n {
                mat[r * n + c] -= factor * mat[k * n + c];
                inv[r * n + c] -= factor * inv[k * n + c];
            }
        }
    }
    Mat::from_vec(n, n, inv)
}

/// Symmetric Jacobi eigendecomposition returning `(eigenvalues, eigenvectors_columns)`.
///
/// Diagonalizes `A = V * diag(lambda) * V^T` where column `j` of `V` is the eigenvector
/// corresponding to `eigenvalues[j]`, sorted descending.
pub fn symmetric_eigen(a: &Mat) -> Result<(Vec<f64>, Mat)> {
    if a.rows != a.cols {
        return Err(GenmodError::DimensionMismatch(
            "symmetric_eigen requires square matrix".to_string(),
        ));
    }
    let n = a.rows;
    let mut d = Mat::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let v = 0.5 * (a.get(i, j) + a.get(j, i));
            if !v.is_finite() {
                return Err(GenmodError::NumericalFailure(
                    "non-finite value in symmetric_eigen".to_string(),
                ));
            }
            d.set(i, j, v);
            d.set(j, i, v);
        }
    }
    let mut v = Mat::identity(n);
    if n <= 1 {
        let vals = if n == 1 { vec![d.get(0, 0)] } else { vec![] };
        return Ok((vals, v));
    }

    let max_sweeps = 64 * n * n + 100;
    for _ in 0..max_sweeps {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = d.get(i, j).abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        let app = d.get(p, p);
        let aqq = d.get(q, q);
        let apq = d.get(p, q);
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        d.set(p, p, app - t * apq);
        d.set(q, q, aqq + t * apq);
        d.set(p, q, 0.0);
        d.set(q, p, 0.0);

        for r in 0..n {
            if r == p || r == q {
                continue;
            }
            let drp = d.get(r, p);
            let drq = d.get(r, q);
            let new_rp = c * drp - s * drq;
            let new_rq = s * drp + c * drq;
            d.set(r, p, new_rp);
            d.set(p, r, new_rp);
            d.set(r, q, new_rq);
            d.set(q, r, new_rq);
        }

        for r in 0..n {
            let vrp = v.get(r, p);
            let vrq = v.get(r, q);
            v.set(r, p, c * vrp - s * vrq);
            v.set(r, q, s * vrp + c * vrq);
        }
    }

    let mut idx: Vec<usize> = (0..n).collect();
    let evals_raw: Vec<f64> = (0..n).map(|i| d.get(i, i)).collect();
    idx.sort_by(|&i, &j| {
        evals_raw[j]
            .partial_cmp(&evals_raw[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut evals = Vec::with_capacity(n);
    let mut v_sorted = Mat::zeros(n, n);
    for (new_c, &old_c) in idx.iter().enumerate() {
        evals.push(evals_raw[old_c]);
        for r in 0..n {
            v_sorted.set(r, new_c, v.get(r, old_c));
        }
    }
    Ok((evals, v_sorted))
}

/// Computes `A^(power)` for a symmetric matrix, clamping eigenvalues at `min_eig`.
pub fn symmetric_power(a: &Mat, power: f64, min_eig: f64) -> Result<Mat> {
    let (evals, vecs) = symmetric_eigen(a)?;
    let n = a.rows;
    let mut out = Mat::zeros(n, n);
    for (k, &ev) in evals.iter().enumerate() {
        let lam = ev.max(min_eig).powf(power);
        for i in 0..n {
            let vik = vecs.get(i, k) * lam;
            for j in i..n {
                out.add_assign(i, j, vik * vecs.get(j, k));
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            out.set(j, i, out.get(i, j));
        }
    }
    Ok(out)
}

/// Symmetrizes and projects a correlation matrix onto the SPD cone with unit diagonal.
pub fn ensure_corr_pd(r: &Mat, min_eig: f64) -> Result<Mat> {
    let n = r.rows;
    if r.cols != n {
        return Err(GenmodError::DimensionMismatch(
            "correlation matrix must be square".to_string(),
        ));
    }
    if cholesky(r).is_ok() {
        return Ok(r.clone());
    }
    let (evals, vecs) = symmetric_eigen(r)?;
    let mut out = Mat::zeros(n, n);
    for (k, &ev) in evals.iter().enumerate() {
        let lam = ev.max(min_eig);
        for i in 0..n {
            let vik = vecs.get(i, k) * lam;
            for j in i..n {
                out.add_assign(i, j, vik * vecs.get(j, k));
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            out.set(j, i, out.get(i, j));
        }
    }
    let inv_sqrt: Vec<f64> = (0..n)
        .map(|i| 1.0 / out.get(i, i).max(min_eig).sqrt())
        .collect();
    for i in 0..n {
        for j in 0..n {
            if i == j {
                out.set(i, j, 1.0);
            } else {
                out.set(i, j, out.get(i, j) * inv_sqrt[i] * inv_sqrt[j]);
            }
        }
    }
    Ok(out)
}
