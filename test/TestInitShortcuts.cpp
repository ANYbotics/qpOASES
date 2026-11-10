/*
 * Copyright 2026 ANYbotics AG
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <qp_oases/qpOASES.hpp>

namespace {

USING_NAMESPACE_QPOASES

constexpr int_t kNrVariables = 12;
constexpr int_t kNrConstraintsIfAny = 10;
constexpr unsigned kNrSeeds = 10;

enum class Storage { DensePointers, DenseMatrices, SparseMatrices };
enum class Hessian { PositiveDefinite, Semidefinite, Identity, Zero };
enum class OptionSet { Mpc, Default };
enum class ConstraintSet { None, Dense, WithEmptyRow };

struct Config {
  Storage storage;
  Hessian hessian;
  OptionSet options;
  ConstraintSet constraints;

  int_t nrConstraints() const { return constraints == ConstraintSet::None ? 0 : kNrConstraintsIfAny; }
};

Options makeOptions(OptionSet set) {
  Options options;
  if (set == OptionSet::Mpc) {
    options.setToMPC();
  } else {
    options.setToDefault();
  }
  options.printLevel = PL_NONE;
  return options;
}

// The QP's matrices as qpOASES Matrix objects, for the Matrix* overloads of init() and hotstart().
struct Matrices {
  std::unique_ptr<SymDenseMat> denseH;
  std::unique_ptr<SymSparseMat> sparseH;
  std::unique_ptr<DenseMatrix> denseA;
  std::unique_ptr<SparseMatrix> sparseA;
  SymmetricMatrix* H = nullptr;
  Matrix* A = nullptr;
};

struct Qp {
  int_t nC = 0;
  std::vector<real_t> H, g, A, lb, ub, lbA, ubA;
  // Views on H and A for the Matrix* overloads; the problems keep shallow copies, so Qp must outlive their use.
  Matrices matrices;
};

void makeMatrices(Qp& qp, Storage storage) {
  Matrices& m = qp.matrices;
  if (storage == Storage::DenseMatrices) {
    if (!qp.H.empty()) m.H = (m.denseH = std::make_unique<SymDenseMat>(kNrVariables, kNrVariables, kNrVariables, qp.H.data())).get();
    if (qp.nC > 0) m.A = (m.denseA = std::make_unique<DenseMatrix>(qp.nC, kNrVariables, kNrVariables, qp.A.data())).get();
  } else if (storage == Storage::SparseMatrices) {
    if (!qp.H.empty()) {
      m.sparseH = std::make_unique<SymSparseMat>(kNrVariables, kNrVariables, kNrVariables, qp.H.data());
      m.sparseH->createDiagInfo();
      m.H = m.sparseH.get();
    }
    if (qp.nC > 0) m.A = (m.sparseA = std::make_unique<SparseMatrix>(qp.nC, kNrVariables, kNrVariables, qp.A.data())).get();
  }
}

// Zero lies strictly inside all bounds and constraints, and the gradient is large enough for the solution to have
// active bounds and constraints. An empty H means the zero Hessian, passed as a null pointer.
Qp makeQp(unsigned seed, const Config& config) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<real_t> value(-1.0, 1.0);
  auto random = [&](int_t size, real_t scale) {
    std::vector<real_t> v(static_cast<size_t>(size));
    for (real_t& entry : v) entry = scale * value(rng);
    return v;
  };

  Qp qp;
  qp.nC = config.nrConstraints();
  if (config.hessian != Hessian::Zero) {
    // H = identity (if positive definite) + M' M, with M of rank nV / 2 when semidefinite.
    const int_t rank = config.hessian == Hessian::Semidefinite ? kNrVariables / 2 : 2 * kNrVariables;
    const std::vector<real_t> M = random(rank * kNrVariables, 1.0);
    const bool addIdentity = config.hessian != Hessian::Semidefinite;
    const bool addProduct = config.hessian != Hessian::Identity;
    qp.H.assign(static_cast<size_t>(kNrVariables * kNrVariables), 0.0);
    for (int_t i = 0; i < kNrVariables; ++i) {
      for (int_t j = 0; j <= i; ++j) {
        real_t sum = (addIdentity && i == j) ? 1.0 : 0.0;
        if (addProduct) {
          for (int_t k = 0; k < rank; ++k) sum += M[k * kNrVariables + i] * M[k * kNrVariables + j];
        }
        qp.H[i * kNrVariables + j] = sum;
        qp.H[j * kNrVariables + i] = sum;
      }
    }
  }
  qp.g = random(kNrVariables, 40.0);
  qp.lb = random(kNrVariables, 1.0);
  qp.ub = random(kNrVariables, 1.0);
  for (int_t i = 0; i < kNrVariables; ++i) {
    qp.lb[i] = -0.5 - std::abs(qp.lb[i]);
    qp.ub[i] = 0.5 + std::abs(qp.ub[i]);
  }
  qp.A = random(qp.nC * kNrVariables, 1.0);
  if (config.constraints == ConstraintSet::WithEmptyRow) {
    std::fill(qp.A.begin(), qp.A.begin() + kNrVariables, 0.0);
  }
  qp.lbA = random(qp.nC, 1.0);
  qp.ubA = random(qp.nC, 1.0);
  for (int_t i = 0; i < qp.nC; ++i) {
    qp.lbA[i] = -0.2 - std::abs(qp.lbA[i]);
    qp.ubA[i] = 0.2 + std::abs(qp.ubA[i]);
  }
  makeMatrices(qp, config.storage);
  return qp;
}

const real_t* dataOrNull(const std::vector<real_t>& v) {
  return v.empty() ? nullptr : v.data();
}

// Upper triangular R with R' R = H, row major, as init() expects it.
std::vector<real_t> choleskyFactor(const std::vector<real_t>& H) {
  std::vector<real_t> R(H.size(), 0.0);
  for (int_t i = 0; i < kNrVariables; ++i) {
    for (int_t j = i; j < kNrVariables; ++j) {
      real_t sum = H[i * kNrVariables + j];
      for (int_t k = 0; k < i; ++k) sum -= R[k * kNrVariables + i] * R[k * kNrVariables + j];
      R[i * kNrVariables + j] = (i == j) ? std::sqrt(sum) : sum / R[i * kNrVariables + i];
    }
  }
  return R;
}

enum class Guess {
  None,
  // x = y = 0 and the working set that init() starts from without a guess (Options::initialStatusBounds).
  ZeroWithInitialStatus,
  EmptyWorkingSet,
  PrimalOnly,
  CholeskyFactor,
};

std::string toString(Guess guess) {
  switch (guess) {
    case Guess::None: return "None";
    case Guess::ZeroWithInitialStatus: return "ZeroWithInitialStatus";
    case Guess::EmptyWorkingSet: return "EmptyWorkingSet";
    case Guess::PrimalOnly: return "PrimalOnly";
    case Guess::CholeskyFactor: return "CholeskyFactor";
  }
  return "";
}

// init() accepts an external Cholesky factor only for a positive definite Hessian and an inactive initial working set.
bool appliesTo(Guess guess, const Config& config) {
  if (guess != Guess::CholeskyFactor) return true;
  return (config.hessian == Hessian::PositiveDefinite || config.hessian == Hessian::Identity) &&
         makeOptions(config.options).initialStatusBounds == ST_INACTIVE;
}

struct Solution {
  returnValue status;
  int_t nrWorkingSetRecalculations;
  int_t nrActive;
  real_t objective;
  std::vector<real_t> x, y;
};

Solution readSolution(const QProblem& problem, returnValue status, int_t nrWorkingSetRecalculations, int_t nC) {
  Solution solution;
  solution.status = status;
  solution.nrWorkingSetRecalculations = nrWorkingSetRecalculations;
  solution.nrActive = problem.getNAC() + problem.getNFX();
  solution.objective = problem.getObjVal();
  solution.x.resize(static_cast<size_t>(kNrVariables));
  solution.y.resize(static_cast<size_t>(kNrVariables + nC));
  problem.getPrimalSolution(solution.x.data());
  problem.getDualSolution(solution.y.data());
  return solution;
}

Solution init(QProblem& problem, Qp& qp, Storage storage, Guess guess) {
  const std::vector<real_t> zeroPrimal(static_cast<size_t>(kNrVariables), 0.0);
  const std::vector<real_t> zeroDual(static_cast<size_t>(kNrVariables + qp.nC), 0.0);
  std::vector<real_t> primal(static_cast<size_t>(kNrVariables));
  for (int_t i = 0; i < kNrVariables; ++i) primal[i] = 0.05 * static_cast<real_t>(i % 3 - 1);
  const std::vector<real_t> R = guess == Guess::CholeskyFactor ? choleskyFactor(qp.H) : std::vector<real_t>{};

  Bounds guessedBounds(kNrVariables);
  Constraints guessedConstraints(qp.nC);
  guessedConstraints.setupAllInactive();
  if (guess == Guess::ZeroWithInitialStatus) {
    const SubjectToStatus initialStatus = problem.getOptions().initialStatusBounds;
    if (initialStatus == ST_LOWER) {
      guessedBounds.setupAllLower();
    } else if (initialStatus == ST_UPPER) {
      guessedBounds.setupAllUpper();
    } else {
      guessedBounds.setupAllFree();
    }
  } else {
    guessedBounds.setupAllFree();
  }

  const bool zeroGuess = guess == Guess::ZeroWithInitialStatus;
  const real_t* xOpt = zeroGuess ? zeroPrimal.data() : (guess == Guess::PrimalOnly ? primal.data() : nullptr);
  const real_t* yOpt = zeroGuess ? zeroDual.data() : nullptr;
  const bool guessSets = zeroGuess || guess == Guess::EmptyWorkingSet;
  Bounds* bounds = guessSets ? &guessedBounds : nullptr;
  Constraints* constraints = guessSets ? &guessedConstraints : nullptr;
  const real_t* cholesky = R.empty() ? nullptr : R.data();

  int_t nrWorkingSetRecalculations = 200;
  returnValue status;
  if (storage == Storage::DensePointers) {
    status = problem.init(dataOrNull(qp.H), qp.g.data(), dataOrNull(qp.A), qp.lb.data(), qp.ub.data(), dataOrNull(qp.lbA),
                          dataOrNull(qp.ubA), nrWorkingSetRecalculations, nullptr, xOpt, yOpt, bounds, constraints, cholesky);
  } else {
    const Matrices& m = qp.matrices;
    status = problem.init(m.H, qp.g.data(), m.A, qp.lb.data(), qp.ub.data(), dataOrNull(qp.lbA), dataOrNull(qp.ubA),
                          nrWorkingSetRecalculations, nullptr, xOpt, yOpt, bounds, constraints, cholesky);
  }
  return readSolution(problem, status, nrWorkingSetRecalculations, qp.nC);
}

Solution hotstart(SQProblem& problem, Qp& qp, Storage storage) {
  int_t nrWorkingSetRecalculations = 200;
  returnValue status;
  if (storage == Storage::DensePointers) {
    status = problem.hotstart(dataOrNull(qp.H), qp.g.data(), dataOrNull(qp.A), qp.lb.data(), qp.ub.data(), dataOrNull(qp.lbA),
                              dataOrNull(qp.ubA), nrWorkingSetRecalculations);
  } else {
    const Matrices& m = qp.matrices;
    status = problem.hotstart(m.H, qp.g.data(), m.A, qp.lb.data(), qp.ub.data(), dataOrNull(qp.lbA), dataOrNull(qp.ubA),
                              nrWorkingSetRecalculations);
  }
  return readSolution(problem, status, nrWorkingSetRecalculations, qp.nC);
}

bool bitwiseEqual(const std::vector<real_t>& a, const std::vector<real_t>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(real_t) * a.size()) == 0;
}

void expectBitwiseEqual(const Solution& a, const Solution& b) {
  EXPECT_EQ(a.status, b.status);
  EXPECT_EQ(a.nrWorkingSetRecalculations, b.nrWorkingSetRecalculations);
  EXPECT_EQ(a.nrActive, b.nrActive);
  EXPECT_TRUE(bitwiseEqual({a.objective}, {b.objective}));
  EXPECT_TRUE(bitwiseEqual(a.x, b.x));
  EXPECT_TRUE(bitwiseEqual(a.y, b.y));
}

class TestInitShortcuts : public ::testing::TestWithParam<Config> {};

// init() on a problem that holds the solution of another QP: its stale x, y and A x must not reach the new solution.
TEST_P(TestInitShortcuts, reusedProblemMatchesNewProblemBitwise) {  // NOLINT
  const Config& config = GetParam();
  if (config.hessian == Hessian::Semidefinite) {
    // Stock qpOASES 3.2.1 gives different bits for a semidefinite Hessian on a reused problem, with or without the
    // init shortcuts.
    GTEST_SKIP();
  }
  for (const Guess guess : {Guess::None, Guess::EmptyWorkingSet, Guess::PrimalOnly, Guess::CholeskyFactor}) {
    if (!appliesTo(guess, config)) continue;
    SCOPED_TRACE("guess " + toString(guess));
    QProblem reused(kNrVariables, config.nrConstraints());
    reused.setOptions(makeOptions(config.options));
    for (unsigned seed = 0; seed < kNrSeeds; ++seed) {
      SCOPED_TRACE(::testing::Message() << "seed " << seed);
      // Each problem gets its own copy: with a semidefinite Hessian, regularisation adds to the diagonal of H in place.
      Qp qpFresh = makeQp(seed, config);
      Qp qpReused = makeQp(seed, config);
      QProblem fresh(kNrVariables, config.nrConstraints());
    fresh.setOptions(makeOptions(config.options));
      const Solution expected = init(fresh, qpFresh, config.storage, guess);
      const Solution actual = init(reused, qpReused, config.storage, guess);
      ASSERT_EQ(expected.status, SUCCESSFUL_RETURN);
      expectBitwiseEqual(actual, expected);
    }
  }
}

// Without a guess, init() takes x = y = 0 and sets A x and the gradient of the auxiliary QP to zero. With an explicit
// zero guess and the same initial working set, it computes both from x and y.
TEST_P(TestInitShortcuts, noGuessMatchesZeroGuessBitwise) {  // NOLINT
  const Config& config = GetParam();
  int_t maxActive = 0;
  for (unsigned seed = 0; seed < kNrSeeds; ++seed) {
    SCOPED_TRACE(::testing::Message() << "seed " << seed);
    Qp qpWithoutGuess = makeQp(seed, config);
    Qp qpWithZeroGuess = makeQp(seed, config);
    QProblem withoutGuess(kNrVariables, config.nrConstraints());
    withoutGuess.setOptions(makeOptions(config.options));
    QProblem withZeroGuess(kNrVariables, config.nrConstraints());
    withZeroGuess.setOptions(makeOptions(config.options));
    const Solution actual = init(withoutGuess, qpWithoutGuess, config.storage, Guess::None);
    const Solution expected = init(withZeroGuess, qpWithZeroGuess, config.storage, Guess::ZeroWithInitialStatus);
    ASSERT_EQ(expected.status, SUCCESSFUL_RETURN);
    expectBitwiseEqual(actual, expected);
    maxActive = std::max(maxActive, expected.nrActive);
  }
  EXPECT_GT(maxActive, 0);
}

// A hotstart with new matrices after init() starts from the state init() left, so that state must not depend on what
// the problem solved before.
TEST_P(TestInitShortcuts, hotstartWithNewMatricesAfterReuseMatchesNewProblemBitwise) {  // NOLINT
  const Config& config = GetParam();
  if (config.hessian == Hessian::Semidefinite) {
    // Stock qpOASES 3.2.1 gives different bits for a semidefinite Hessian on a reused problem, with or without the
    // init shortcuts.
    GTEST_SKIP();
  }
  SQProblem reused(kNrVariables, config.nrConstraints());
    reused.setOptions(makeOptions(config.options));
  for (unsigned seed = 0; seed < kNrSeeds; ++seed) {
    SCOPED_TRACE(::testing::Message() << "seed " << seed);
    Qp qpFresh = makeQp(seed, config);
    Qp nextFresh = makeQp(seed + 1000, config);
    Qp qpReused = makeQp(seed, config);
    Qp nextReused = makeQp(seed + 1000, config);
    SQProblem fresh(kNrVariables, config.nrConstraints());
    fresh.setOptions(makeOptions(config.options));
    ASSERT_EQ(init(fresh, qpFresh, config.storage, Guess::None).status, SUCCESSFUL_RETURN);
    const Solution expected = hotstart(fresh, nextFresh, config.storage);
    ASSERT_EQ(init(reused, qpReused, config.storage, Guess::None).status, SUCCESSFUL_RETURN);
    const Solution actual = hotstart(reused, nextReused, config.storage);
    ASSERT_EQ(expected.status, SUCCESSFUL_RETURN);
    expectBitwiseEqual(actual, expected);
  }
}

std::string configName(const ::testing::TestParamInfo<Config>& info) {
  const Config& c = info.param;
  static const char* const storage[] = {"DensePointers", "DenseMatrices", "SparseMatrices"};
  static const char* const hessian[] = {"PositiveDefinite", "Semidefinite", "Identity", "ZeroHessian"};
  static const char* const options[] = {"Mpc", "Default"};
  static const char* const constraints[] = {"NoConstraints", "Constraints", "EmptyRow"};
  return std::string(storage[static_cast<int>(c.storage)]) + "_" + hessian[static_cast<int>(c.hessian)] + "_" +
         options[static_cast<int>(c.options)] + "_" + constraints[static_cast<int>(c.constraints)];
}

std::vector<Config> allConfigs() {
  std::vector<Config> configs;
  for (const Storage s : {Storage::DensePointers, Storage::DenseMatrices, Storage::SparseMatrices})
    for (const Hessian h : {Hessian::PositiveDefinite, Hessian::Semidefinite, Hessian::Identity, Hessian::Zero})
      for (const OptionSet o : {OptionSet::Mpc, OptionSet::Default})
        for (const ConstraintSet c : {ConstraintSet::None, ConstraintSet::Dense, ConstraintSet::WithEmptyRow})
          configs.push_back({s, h, o, c});
  return configs;
}

INSTANTIATE_TEST_SUITE_P(AllConfigs, TestInitShortcuts, ::testing::ValuesIn(allConfigs()), configName);

// Exposes the protected Ax, Ax_l and Ax_u.
class InspectableProblem : public QProblem {
 public:
  using QProblem::QProblem;
  std::vector<real_t> constraintValues() const {
    std::vector<real_t> values;
    for (const real_t* v : {Ax, Ax_l, Ax_u}) values.insert(values.end(), v, v + getNC());
    return values;
  }
};

// init() fails after setupQPdata when the Hessian is diagonal with a negative entry and bound flipping is off. A x is
// then never computed, and init() leaves it zero.
TEST(TestInitShortcutsFailure, failedInitLeavesConstraintValuesZeroAndReinitMatchesNewProblem) {  // NOLINT
  const Config config{Storage::DensePointers, Hessian::PositiveDefinite, OptionSet::Mpc, ConstraintSet::Dense};
  Options options = makeOptions(config.options);
  options.enableFlippingBounds = BT_FALSE;

  Qp invalid = makeQp(0, config);
  std::fill(invalid.H.begin(), invalid.H.end(), 0.0);
  for (int_t i = 0; i < kNrVariables; ++i) invalid.H[i * kNrVariables + i] = (i == 0) ? -1.0 : 1.0;

  InspectableProblem problem(kNrVariables, config.nrConstraints());
  problem.setOptions(options);
  ASSERT_NE(init(problem, invalid, config.storage, Guess::None).status, SUCCESSFUL_RETURN);
  for (const real_t value : problem.constraintValues()) EXPECT_EQ(value, 0.0);

  Qp valid = makeQp(1, config);
  Qp validFresh = makeQp(1, config);
  QProblem fresh(kNrVariables, config.nrConstraints());
  fresh.setOptions(options);
  const Solution expected = init(fresh, validFresh, config.storage, Guess::None);
  ASSERT_EQ(expected.status, SUCCESSFUL_RETURN);
  expectBitwiseEqual(init(problem, valid, config.storage, Guess::None), expected);
}

}  // namespace
