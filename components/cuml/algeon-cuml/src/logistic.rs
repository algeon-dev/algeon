use cudf::{DataType, DenseMatrixLayout, Exec, Series, TypeId, runtime::ExecutionBindingId};

use crate::{
    ClassPrediction, DeviceBuffer, DeviceMatrix, Error, ErrorCode, FailurePhase, MatrixLayout, Result,
    error::{check_status, error, from_cudf, invalid_input},
    labels::{adopt_labels, validate_class_labels},
    resources::CumlResources,
};

unsafe extern "C" {
    fn cuml_glm_qn_fit(
        handle: cuml_sys::cuml_handle_t,
        input: *mut f32,
        rows: i32,
        columns: i32,
        classes: i32,
        column_major: i32,
        labels: *const f32,
        coefficients: *mut f32,
        loss: i32,
        penalty_l1: f64,
        penalty_l2: f64,
        max_iter: i32,
        linesearch_max_iter: i32,
        lbfgs_memory: i32,
        fit_intercept: i32,
        penalty_normalized: i32,
        grad_tol: f64,
        change_tol: f64,
        objective: *mut f64,
        iterations: *mut i32,
        stop: *mut cuml_sys::cuml_qn_stop_t,
    ) -> cuml_sys::cuml_status_t;
}

#[derive(Debug, Clone, Copy)]
pub struct LogisticRegressionParams {
    pub penalty_l1: f64,
    pub penalty_l2: f64,
    pub max_iterations: usize,
    pub linesearch_max_iterations: usize,
    pub lbfgs_memory: usize,
    pub fit_intercept: bool,
    pub penalty_normalized: bool,
    pub tolerance: f64,
    pub change_tolerance: f64,
    /// Whether a fit that does not converge fails with
    /// [`ErrorCode::NonConvergence`]. When false, the model holds the last
    /// iterate and [`LogisticRegressionFit::stop`] tells how the solver stopped.
    pub fail_on_nonconvergence: bool,
}

impl Default for LogisticRegressionParams {
    fn default() -> Self {
        Self {
            penalty_l1: 0.0,
            penalty_l2: 0.0,
            max_iterations: 1000,
            linesearch_max_iterations: 50,
            lbfgs_memory: 5,
            fit_intercept: true,
            penalty_normalized: true,
            tolerance: 1e-4,
            change_tolerance: 1e-5,
            fail_on_nonconvergence: true,
        }
    }
}

impl LogisticRegressionParams {
    fn validate(self, op: &'static str) -> Result<()> {
        if !self.penalty_l1.is_finite()
            || self.penalty_l1 < 0.0
            || !self.penalty_l2.is_finite()
            || self.penalty_l2 < 0.0
            || self.max_iterations == 0
            || self.linesearch_max_iterations == 0
            || self.lbfgs_memory == 0
            || !self.tolerance.is_finite()
            || self.tolerance < 0.0
            || !self.change_tolerance.is_finite()
            || self.change_tolerance < 0.0
        {
            return Err(invalid_input(op, "QN logistic regression parameters are invalid"));
        }
        for value in [self.max_iterations, self.linesearch_max_iterations, self.lbfgs_memory] {
            i32::try_from(value).map_err(|_| {
                error(ErrorCode::SizeOverflow, FailurePhase::Preflight, op, "QN integer parameter exceeds i32")
            })?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogisticRegressionFit {
    pub objective: f64,
    pub iterations: usize,
    pub stop: LogisticRegressionStop,
}

/// Why the solver of [`LogisticRegressionModel::fit`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogisticRegressionStop {
    /// The fit met `tolerance` or `change_tolerance`, or the solver found no
    /// further step within `change_tolerance` of the minimum. The second case
    /// is common with many rows, where single-precision rounding of the
    /// objective hides the remaining decrease. The distance to the minimum is
    /// estimated from the gradient and the curvature, so it does not depend on
    /// the units of the features.
    ///
    /// The solver applies `change_tolerance` to the decrease of the objective
    /// over ten iterations. With an L1 penalty and features whose ranges differ
    /// by orders of magnitude, that test can pass far from the minimum.
    Converged,
    /// The fit used `max_iterations` without meeting a tolerance.
    MaxIterations,
    /// The solver found no further step although the objective is above its
    /// minimum by more than `change_tolerance`. Features whose ranges differ by
    /// orders of magnitude cause this; the coefficients can still be near zero.
    Stalled,
}

pub struct LogisticRegressionModel {
    coefficients: DeviceBuffer<f32>,
    n_features: usize,
    n_classes: usize,
    fit_intercept: bool,
    loss: i32,
    binding_id: ExecutionBindingId,
}

/// The error for a fit that did not converge, or `None` for one that did.
fn non_convergence_error(
    op: &'static str,
    params: LogisticRegressionParams,
    fit: LogisticRegressionFit,
) -> Option<Error> {
    let (message, remedy) = match fit.stop {
        LogisticRegressionStop::Converged => return None,
        LogisticRegressionStop::MaxIterations => (
            "logistic regression did not converge within max_iterations",
            "scale the features, raise max_iterations, or raise tolerance or change_tolerance, or set fail_on_nonconvergence to \
             false to accept the last iterate",
        ),
        LogisticRegressionStop::Stalled => (
            "logistic regression did not converge: the solver found no further step before the objective reached its minimum",
            "scale the features to similar ranges, or raise change_tolerance, or set fail_on_nonconvergence to false to accept \
             the last iterate",
        ),
    };
    Some(
        error(ErrorCode::NonConvergence, FailurePhase::OutputValidation, op, message)
            .with_detail("algorithm", "logistic_regression")
            .with_detail("iterations", fit.iterations)
            .with_detail("max_iterations", params.max_iterations)
            .with_detail("remedy", remedy),
    )
}

impl LogisticRegressionModel {
    pub fn coefficients(&self) -> &DeviceBuffer<f32> {
        &self.coefficients
    }
    pub fn n_features(&self) -> usize {
        self.n_features
    }
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    pub fn fit(
        resources: &CumlResources,
        input: &DeviceMatrix<'_>,
        labels: &Series,
        params: LogisticRegressionParams,
    ) -> Result<(Self, LogisticRegressionFit)> {
        const OP: &str = "LogisticRegressionModel::fit";
        params.validate(OP)?;
        let rows = i32::try_from(input.rows()).map_err(|_| size_error(OP, "row count exceeds i32"))?;
        let columns = i32::try_from(input.columns()).map_err(|_| size_error(OP, "feature count exceeds i32"))?;
        if rows < 2 || columns < 1 {
            return Err(invalid_input(OP, "expected at least two rows and one feature"));
        }
        if input.binding_id() != resources.binding_id() {
            return Err(error(
                ErrorCode::RuntimeBindingMismatch,
                FailurePhase::Preflight,
                OP,
                "input and resources use different execution bindings",
            ));
        }
        if labels.len() != input.rows() {
            return Err(invalid_input(OP, "label count must match training rows"));
        }
        let labels = adopt_labels(resources, labels, OP)?;
        let classes = validate_class_labels(&labels, OP)?;
        let class_count = i32::try_from(classes).map_err(|_| size_error(OP, "class count exceeds i32"))?;
        if class_count < 2 {
            return Err(invalid_input(OP, "n_classes must be at least two"));
        }
        // Pinned QN expects C=2 for binary logistic loss but stores one
        // coefficient vector; softmax stores a vector for each class.
        let n_outputs = if classes == 2 { 1 } else { class_count };
        let loss = if classes == 2 { 0 } else { 2 };
        let coefficients_len = input
            .columns()
            .checked_add(usize::from(params.fit_intercept))
            .and_then(|width| width.checked_mul(n_outputs as usize))
            .ok_or_else(|| size_error(OP, "coefficient extent overflow"))?;
        resources.validate_exact_binding(OP)?;
        let mut coefficients = DeviceBuffer::new(resources, coefficients_len)?;
        let labels_f32 =
            labels.on(Exec::RETAINED).astype(DataType::new(TypeId::Float32)).map_err(|e| from_cudf(OP, e))?;
        let labels_ptr = labels_f32.as_column().device_data_ptr().map_err(|e| from_cudf(OP, e))?.cast();
        let mut objective = 0.0_f64;
        let mut iterations = 0_i32;
        let mut stop = cuml_sys::CUML_QN_STALLED;
        let params_copy = params;
        let input_ptr = input.as_ptr().cast_mut().cast();
        let coefficient_ptr = coefficients.as_mut_ptr()?.cast();
        resources.with_native(OP, |handle| {
            // SAFETY: all pointers are live, device-resident buffers bound to the current handle.
            check_status(
                unsafe {
                    cuml_glm_qn_fit(
                        handle,
                        input_ptr,
                        rows,
                        columns,
                        class_count,
                        i32::from(input.layout() == MatrixLayout::ColumnMajor),
                        labels_ptr,
                        coefficient_ptr,
                        loss,
                        params_copy.penalty_l1,
                        params_copy.penalty_l2,
                        params_copy.max_iterations as i32,
                        params_copy.linesearch_max_iterations as i32,
                        params_copy.lbfgs_memory as i32,
                        i32::from(params_copy.fit_intercept),
                        i32::from(params_copy.penalty_normalized),
                        params_copy.tolerance,
                        params_copy.change_tolerance,
                        &mut objective,
                        &mut iterations,
                        &mut stop,
                    )
                },
                OP,
            )
        })?;
        coefficients.validate_finite(OP)?;
        if !objective.is_finite() || iterations < 0 || iterations as usize > params.max_iterations {
            return Err(error(
                ErrorCode::InvariantViolation,
                FailurePhase::OutputValidation,
                OP,
                "native QN fit returned invalid objective or iteration count",
            ));
        }
        let stop = match stop {
            cuml_sys::CUML_QN_CONVERGED => LogisticRegressionStop::Converged,
            cuml_sys::CUML_QN_MAX_ITERATIONS => LogisticRegressionStop::MaxIterations,
            _ => LogisticRegressionStop::Stalled,
        };
        let fit = LogisticRegressionFit { objective, iterations: iterations as usize, stop };
        if params.fail_on_nonconvergence
            && let Some(failure) = non_convergence_error(OP, params, fit)
        {
            return Err(failure);
        }
        Ok((
            Self {
                coefficients,
                n_features: input.columns(),
                n_classes: classes,
                fit_intercept: params.fit_intercept,
                loss,
                binding_id: resources.binding_id(),
            },
            fit,
        ))
    }

    /// Computes the predicted class and probability for each input row from decision scores.
    /// Binary models evaluate the logistic sigmoid of the class-1 score; multiclass
    /// models normalize scores across classes via softmax.
    pub fn predict(&self, resources: &CumlResources, input: &DeviceMatrix<'_>) -> Result<ClassPrediction> {
        const OP: &str = "LogisticRegressionModel::predict";
        let rows = i32::try_from(input.rows()).map_err(|_| size_error(OP, "row count exceeds i32"))?;
        let columns = i32::try_from(input.columns()).map_err(|_| size_error(OP, "feature count exceeds i32"))?;
        if rows < 1
            || columns != self.n_features as i32
            || input.binding_id() != self.binding_id
            || resources.binding_id() != self.binding_id
        {
            return Err(error(
                ErrorCode::RuntimeBindingMismatch,
                FailurePhase::Preflight,
                OP,
                "model, input, and resources must share a binding and feature shape",
            ));
        }
        // Binary logistic loss stores one score per row, softmax one per class.
        let scores_per_row = if self.n_classes == 2 { 1 } else { self.n_classes };
        let scores_len = input
            .rows()
            .checked_mul(scores_per_row)
            .filter(|len| i32::try_from(*len).is_ok())
            .ok_or_else(|| size_error(OP, "score count exceeds i32"))?;
        resources.validate_exact_binding(OP)?;
        let mut scores = DeviceBuffer::new(resources, scores_len)?;
        let input_ptr = input.as_ptr();
        let coefficients_ptr = self.coefficients.as_ptr()?.cast();
        let scores_ptr = scores.as_mut_ptr()?.cast();
        resources.with_native(OP, |handle| {
            // SAFETY: model and input buffers remain alive for the native call.
            check_status(
                unsafe {
                    cuml_sys::cuml_glm_qn_decision_function(
                        handle,
                        input_ptr.cast(),
                        rows,
                        columns,
                        self.n_classes as i32,
                        i32::from(input.layout() == MatrixLayout::ColumnMajor),
                        coefficients_ptr,
                        self.loss,
                        i32::from(self.fit_intercept),
                        scores_ptr,
                    )
                },
                OP,
            )
        })?;
        scores.validate_finite(OP)?;
        let flat = scores.into_column()?;
        let runtime = resources.runtime();
        if scores_per_row == 1 {
            let score = Series::from_column(flat).map_err(|e| from_cudf(OP, e))?;
            return ClassPrediction::from_logistic_score(runtime, score, OP);
        }
        let columns = runtime
            .unpack_dense_matrix(flat, input.rows(), scores_per_row, DenseMatrixLayout::RowMajor)
            .map_err(|e| from_cudf(OP, e))?;
        ClassPrediction::from_softmax_scores(runtime, columns, OP)
    }
}

fn size_error(op: &'static str, message: &'static str) -> Error {
    error(ErrorCode::SizeOverflow, FailurePhase::Preflight, op, message)
}
