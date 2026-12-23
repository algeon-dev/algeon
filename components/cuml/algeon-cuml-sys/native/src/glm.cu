#include "cuml_rust/glm.h"
#include "shim_common.hpp"

// cuML's public qnFit discards the solver's return code, so the fit
// instantiates the private solver headers of the pinned cuML source.
#include <glm/qn/qn.cuh>

#include <cuml/linear_model/glm.hpp>
#include <cuml/linear_model/qn.h>
#include <cuda_runtime_api.h>
#include <raft/core/handle.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <cuda/std/functional>
#include <cuda/stream>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

cuml_status_t cuml_record_error(cuml_status_t status, char const* message) noexcept;
raft::handle_t& cuml_handle_raft(cuml_handle_t handle);

namespace {
ML::GLM::qn_params make_params(int32_t loss, double penalty_l1, double penalty_l2,
                               int32_t max_iter, int32_t linesearch_max_iter,
                               int32_t lbfgs_memory, int32_t fit_intercept,
                               int32_t penalty_normalized, double grad_tol,
                               double change_tol)
{
  if ((loss != ML::GLM::QN_LOSS_LOGISTIC && loss != ML::GLM::QN_LOSS_SOFTMAX) ||
      !std::isfinite(penalty_l1) || penalty_l1 < 0 ||
      !std::isfinite(penalty_l2) || penalty_l2 < 0 ||
      max_iter <= 0 || linesearch_max_iter <= 0 || lbfgs_memory <= 0 ||
      !std::isfinite(grad_tol) || grad_tol < 0 ||
      !std::isfinite(change_tol) || change_tol < 0) {
    throw std::invalid_argument("QN logistic regression parameters are invalid");
  }
  ML::GLM::qn_params p;
  p.loss = static_cast<ML::GLM::qn_loss_type>(loss);
  p.penalty_l1 = penalty_l1;
  p.penalty_l2 = penalty_l2;
  p.max_iter = max_iter;
  p.linesearch_max_iter = linesearch_max_iter;
  p.lbfgs_memory = lbfgs_memory;
  p.fit_intercept = fit_intercept != 0;
  p.penalty_normalized = penalty_normalized != 0;
  p.grad_tol = grad_tol;
  p.change_tol = change_tol;
  p.verbose = static_cast<int>(cuml_native_log_level);
  return p;
}
void validate(cuml_handle_t handle, const void* const* pointers, size_t count,
              int32_t min_rows, int32_t rows, int32_t columns, int32_t classes)
{
  if (handle == nullptr) throw std::invalid_argument("handle is null");
  for (size_t i = 0; i < count; ++i) {
    if (pointers[i] == nullptr) throw std::invalid_argument("required buffer is null");
  }
  if (rows < min_rows || columns < 1 || classes < 1) {
    throw std::invalid_argument("QN dimensions are out of range");
  }
}

using ML::SimpleDenseMat;
using ML::SimpleVec;

struct design_matrix {
  float const* values;
  std::size_t rows;
  std::size_t columns;
  bool column_major;
};

// Replaces the scores, one column per row and one entry per target, with the
// second derivative of the row's loss in each score.
void scores_to_curvature(SimpleDenseMat<float>& scores, cuda::stream_ref stream)
{
  auto const targets = static_cast<std::size_t>(scores.m);
  auto* const data   = scores.data;
  thrust::for_each_n(
    rmm::exec_policy_nosync(stream),
    thrust::counting_iterator<std::size_t>(0),
    static_cast<std::size_t>(scores.n),
    [data, targets] __device__(std::size_t row) {
      auto* const score = data + row * targets;
      if (targets == 1) {
        auto const odds = std::exp(-std::abs(score[0]));
        score[0]        = odds / ((1 + odds) * (1 + odds));
        return;
      }
      float largest = score[0];
      for (std::size_t k = 1; k < targets; ++k) { largest = std::max(largest, score[k]); }
      float sum = 0;
      for (std::size_t k = 0; k < targets; ++k) {
        score[k] = std::exp(score[k] - largest);
        sum += score[k];
      }
      for (std::size_t k = 0; k < targets; ++k) {
        auto const probability = score[k] / sum;
        score[k]               = probability * (1 - probability);
      }
    });
}

// Estimates how far the penalized objective at `coefficients` is above its
// minimum: the sum of g^2 / 2h over the coefficients, with the gradient g and
// the second derivative h of the objective in that coefficient. Scaling a
// feature scales g^2 and h alike, so the estimate does not depend on the units
// of the features, unlike the gradient that the solver compares with grad_tol.
// Overwrites `scores`.
template <typename Loss>
double remaining_decrease(raft::handle_t const& handle,
                          ML::GLM::qn_params const& params,
                          Loss& loss,
                          design_matrix const& design,
                          ML::SimpleMat<float> const& input,
                          SimpleVec<float> const& labels,
                          SimpleDenseMat<float>& scores,
                          SimpleVec<float> const& coefficients)
{
  namespace qn = ML::GLM::detail;
  cuda::stream_ref const stream = handle.get_stream();
  auto const rows       = design.rows;
  auto const targets    = static_cast<std::size_t>(loss.C);
  auto const parameters = static_cast<std::size_t>(loss.n_param);
  double const scale    = params.penalty_normalized ? 1.0 / static_cast<double>(rows) : 1.0;
  double const l1       = params.penalty_l1 * scale;
  double const l2       = params.penalty_l2 * scale;

  qn::Tikhonov<float> penalty(static_cast<float>(l2));
  qn::RegularizedGLM<float, Loss, decltype(penalty)> objective(&loss, &penalty);
  qn::GLMWithData<float, decltype(objective)> evaluate(&objective, input, labels, scores);
  rmm::device_uvector<float> gradient(parameters, stream);
  rmm::device_scalar<float> value(stream);
  SimpleVec<float> gradient_view(gradient.data(), loss.n_param);
  evaluate(coefficients, gradient_view, value.data(), stream.get());

  SimpleDenseMat<float> weights(coefficients.data, loss.C, loss.dims);
  qn::linearFwd(handle, scores, input, weights);
  scores_to_curvature(scores, stream);

  std::vector<float> host_gradient(parameters);
  std::vector<float> host_coefficients(parameters);
  raft::copy(host_gradient.data(), gradient.data(), parameters, stream);
  raft::copy(host_coefficients.data(), coefficients.data, parameters, stream);
  stream.sync();

  double decrease = 0;
  for (std::size_t parameter = 0; parameter < parameters; ++parameter) {
    auto const target    = parameter % targets;
    auto const column    = parameter / targets;
    bool const intercept = column == design.columns;
    double slope         = host_gradient[parameter];
    if (!intercept && l1 > 0) {
      // The one-sided derivative of the L1 term, as in the solver's OWL-QN path.
      auto const coefficient = host_coefficients[parameter];
      slope = coefficient != 0 ? slope + std::copysign(l1, coefficient)
                               : std::copysign(std::max(std::abs(slope) - l1, 0.0), slope);
    }
    if (slope == 0) { continue; }
    auto const* const curvature = scores.data + target;
    auto const* const feature   = design.values + (design.column_major ? column * rows : column);
    auto const stride           = design.column_major ? std::size_t{1} : design.columns;
    double const sum            = thrust::transform_reduce(
      rmm::exec_policy(stream),
      thrust::counting_iterator<std::size_t>(0),
      thrust::counting_iterator<std::size_t>(rows),
      [curvature, feature, stride, targets, intercept] __device__(std::size_t row) -> double {
        double const x = intercept ? 1.0 : feature[row * stride];
        return curvature[row * targets] * x * x;
      },
      0.0,
      cuda::std::plus<double>{});
    decrease += slope * slope / (2 * (sum / static_cast<double>(rows) + (intercept ? 0 : l2)));
  }
  return decrease;
}

template <typename Loss>
cuml_qn_stop_t fit(raft::handle_t const& handle,
                   ML::GLM::qn_params const& params,
                   Loss&& loss,
                   design_matrix const& design,
                   float* labels,
                   float* coefficients,
                   float* objective,
                   int* iterations)
{
  namespace qn = ML::GLM::detail;
  auto const rows = static_cast<int>(design.rows);
  rmm::device_uvector<float> scores_storage(static_cast<std::size_t>(loss.C) * design.rows, handle.get_stream());
  SimpleDenseMat<float> scores(scores_storage.data(), loss.C, rows);
  SimpleDenseMat<float> const input(const_cast<float*>(design.values),
                                    rows,
                                    static_cast<int>(design.columns),
                                    design.column_major ? ML::COL_MAJOR : ML::ROW_MAJOR);
  SimpleVec<float> const label_view(labels, rows);
  auto const outcome =
    qn::qn_fit<float>(handle, params, loss, input, label_view, scores, coefficients, objective, iterations);
  if (outcome == qn::OPT_SUCCESS) { return CUML_QN_CONVERGED; }
  if (outcome == qn::OPT_MAX_ITERS_REACHED) { return CUML_QN_MAX_ITERATIONS; }
  if (outcome == qn::OPT_INVALID_ARGS) {
    throw std::invalid_argument("the QN solver rejected its parameters");
  }
  // The line search found no lower objective, or a step was not finite, and the
  // solver returned to its last valid point. Near the minimum this is ordinary:
  // single-precision rounding of the objective hides the remaining decrease.
  // With badly scaled features it happens far from the minimum.
  SimpleVec<float> const solution(coefficients, loss.n_param);
  auto const remaining =
    remaining_decrease(handle, params, loss, design, input, label_view, scores, solution);
  // No term of the objective is negative, so it also bounds its own decrease.
  // This covers separable classes without a penalty, whose minimum is at
  // infinity, and an estimate that is not a number.
  auto const reached = static_cast<double>(*objective);
  return std::min(reached, remaining) <= params.change_tol * std::max(1.0, reached) ? CUML_QN_CONVERGED
                                                                                   : CUML_QN_STALLED;
}
}

extern "C" cuml_status_t cuml_glm_qn_fit(
    cuml_handle_t handle, float* input, int32_t rows, int32_t columns,
    int32_t classes, int32_t column_major, float* labels, float* coefficients,
    int32_t loss, double penalty_l1, double penalty_l2, int32_t max_iter,
    int32_t linesearch_max_iter, int32_t lbfgs_memory, int32_t fit_intercept,
    int32_t penalty_normalized, double grad_tol, double change_tol,
    double* objective, int32_t* iterations, cuml_qn_stop_t* stop)
{
  const void* buffers[]{input, labels, coefficients, objective, iterations, stop};
  cuml_clear_error();
  if (handle == nullptr) return cuml_record_error(CUML_ERROR_NULL, "QN handle is null");
  for (auto buffer : buffers) if (buffer == nullptr) return cuml_record_error(CUML_ERROR_NULL, "QN input or output buffer is null");
  CUML_RUST_TRY {
    validate(handle, buffers, 6, 2, rows, columns, classes);
    if (column_major != 0 && column_major != 1) throw std::invalid_argument("matrix layout is invalid");
    auto p = make_params(loss, penalty_l1, penalty_l2, max_iter,
                         linesearch_max_iter, lbfgs_memory, fit_intercept,
                         penalty_normalized, grad_tol, change_tol);
    auto& raft_handle = cuml_handle_raft(handle);
    auto const width = static_cast<size_t>(columns) + (p.fit_intercept ? 1U : 0U);
    auto const targets = loss == ML::GLM::QN_LOSS_LOGISTIC ? 1U : static_cast<size_t>(classes);
    auto const count = width * targets;
    auto const memset_status = cudaMemsetAsync(coefficients, 0, count * sizeof(float), raft_handle.get_stream().get());
    if (memset_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(memset_status));
    float f = 0;
    int num_iters = 0;
    design_matrix const design{
      input, static_cast<std::size_t>(rows), static_cast<std::size_t>(columns), column_major != 0};
    *stop = loss == ML::GLM::QN_LOSS_LOGISTIC
              ? fit(raft_handle, p, ML::GLM::detail::LogisticLoss<float>(raft_handle, columns, p.fit_intercept),
                    design, labels, coefficients, &f, &num_iters)
              : fit(raft_handle, p, ML::GLM::detail::Softmax<float>(raft_handle, columns, classes, p.fit_intercept),
                    design, labels, coefficients, &f, &num_iters);
    *objective = f;
    *iterations = num_iters;
    return CUML_SUCCESS;
  } CUML_RUST_CATCH
}

// Writes the linear scores in sample-major order: `rows` entries for binary
// logistic loss (one coefficient vector), `rows * classes` for softmax.
extern "C" cuml_status_t cuml_glm_qn_decision_function(
    cuml_handle_t handle, const float* input, int32_t rows, int32_t columns,
    int32_t classes, int32_t column_major, const float* coefficients,
    int32_t loss, int32_t fit_intercept, float* scores)
{
  const void* buffers[]{input, coefficients, scores};
  cuml_clear_error();
  if (handle == nullptr) return cuml_record_error(CUML_ERROR_NULL, "QN handle is null");
  for (auto buffer : buffers) if (buffer == nullptr) return cuml_record_error(CUML_ERROR_NULL, "QN input or output buffer is null");
  CUML_RUST_TRY {
    validate(handle, buffers, 3, 1, rows, columns, classes);
    if (column_major != 0 && column_major != 1) throw std::invalid_argument("matrix layout is invalid");
    auto p = make_params(loss, 0, 0, 1, 1, 1, fit_intercept, 0, 0, 0);
    ML::GLM::qnDecisionFunction<float, int>(cuml_handle_raft(handle), p,
                                            const_cast<float*>(input), column_major != 0,
                                            rows, columns, classes,
                                            const_cast<float*>(coefficients), scores);
    return CUML_SUCCESS;
  } CUML_RUST_CATCH
}
