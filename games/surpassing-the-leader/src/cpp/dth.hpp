#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>
#include <tuple>
#include <utility>
#include <optional>
#include <span>

namespace dth {

class HighsBackend;

template <typename T>
class MappedArray;

using ProfileId = std::uint32_t;
using ChildId = std::int32_t;
using ClassId = std::uint64_t;
using Potential = std::uint16_t;

inline constexpr std::size_t kActions = 60;
inline constexpr std::size_t kCapacity = 300;
inline constexpr std::size_t kPenalty = 60;
inline constexpr std::size_t kAliveProfiles = 16'711;
inline constexpr std::size_t kDeadProfileBase = 16'711;
inline constexpr std::size_t kCanonicalProfiles = 17'011;
inline constexpr ClassId kCanonicalClasses = 289'374'121ULL;
inline constexpr std::size_t kDeadRho = kCapacity + 1;
inline constexpr std::size_t kMaxProfilePotential = 600;
inline constexpr std::size_t kMaxClassPotential = 1'200;

inline constexpr double kSaddleTolerance = 1e-6;
inline constexpr double kPolicyMassFloor = 1e-9;
inline constexpr std::uint8_t kUnsolvedKind = 255;

/// Per-profile rule tables. st, ttd, potential, revival and failure_child hold one entry per
/// profile id. success_child is row-major: success_child[profile * kActions + action].
/// alive_id is TTD-major: alive_id[ttd * kCapacity + st], 301 TTD rows of 300 ST entries.
/// buckets[v] lists the profiles of potential v.
struct ProfileTable {
    std::size_t profile_count{};
    std::vector<std::int16_t>st{};
    std::vector<std::int16_t>ttd{};
    std::vector<Potential>potential{};
    std::vector<double>revival{};

    std::vector<ChildId>success_child{};
    std::vector<ChildId>failure_child{};

    std::vector<ChildId>alive_id{};

    std::array<std::vector<ProfileId>, kMaxProfilePotential + 1> buckets{};

};

struct TransitionValues{
    std::array<double, kActions> success{};
    double failed{};
};

struct Policy {
    std::array<double, kActions> mass{};
};

struct PureSaddleScan {
    double maximin;
    double minimax;
    std::size_t best_drop;
    std::size_t best_check; 
};

struct Certificate {
    double lower{};
    double upper{};
    double midpoint{};
    double gap{};
};

struct Certified {
  Policy drop{};
  Policy check{};
  Certificate certificate{};
};

struct MatrixScratch {
    std::array<double, kActions * kActions> matrix;
};

enum class SolverKind : std::uint8_t {
    Pure = 0,
    Support = 1,
    LinearProgram = 2,
};

enum class SolverRoute : std::uint8_t {
    Pure = 0,
    WarmSupport = 1,
    FullSupport = 2,
    LinearProgram = 3,
};

struct SolveResult{
    Certificate certificate{};
    Policy drop_policy{};
    Policy check_policy{};
    SolverRoute route{SolverRoute::Pure};
};

[[nodiscard]] constexpr SolverKind solver_kind_for(const SolverRoute route) noexcept
    {
        if (route == SolverRoute::Pure) return SolverKind::Pure;
        if (route == SolverRoute::LinearProgram) {
            return SolverKind::LinearProgram;
        }
        return SolverKind::Support;
    }

struct RouteCounters {
    std::uint64_t pure{};
    std::uint64_t warm_support{};
    std::uint64_t full_support{};
    std::uint64_t linear_program{};
};

[[nodiscard]] bool survives_injection(int st, int ttd);
[[nodiscard]] double revival_probability(int st, int ttd);

ProfileTable begin_canonical_profile_table();
ProfileId quotient_profile_id(const ProfileTable& table, int st, int ttd);

void finish_profile_table(ProfileTable& table);

ClassId encode_class(const ProfileTable& table, ProfileId checker, ProfileId dropper);
std::pair<ProfileId, ProfileId> decode_class(const ProfileTable& table, ClassId class_id);
ClassId swapped_child_class(const ProfileTable& table, ProfileId dropper, ProfileId child_profile);
Potential class_potential(const ProfileTable& table, ClassId class_id);

void build_buckets(ProfileTable& table);
void validate_profile_edges(const ProfileTable& table);
int layer_size(const ProfileTable& table, Potential potential);

TransitionValues assemble_transition_values(const ProfileTable& table, const MappedArray<double>& values, ProfileId checker, ProfileId dropper);
double matrix_cell(const TransitionValues& t, std::size_t drop, std::size_t check);

[[nodiscard]] std::optional<Policy> normalize_policy(Policy raw, double negative_limit) noexcept;
[[nodiscard]] std::optional<Certified> certify(const TransitionValues& t, Policy raw_drop, Policy raw_check, double negative_limit);

[[nodiscard]] PureSaddleScan scan_pure_saddle(const TransitionValues& t);
[[nodiscard]] std::optional<Certified>  try_pure_saddle(const TransitionValues& t);

[[nodiscard]] std::optional<Certified> try_support(
    const TransitionValues& t,
    std::span<const std::size_t> drop_indices,
    std::span<const std::size_t> check_indices,
    HighsBackend& backend,
    MatrixScratch& scratch);
[[nodiscard]] std::optional<Certified> try_linear_program(const TransitionValues& t, HighsBackend& backend, MatrixScratch& scratch);
/// Return the clipped equalizer recurrence pair only when it passes the full-matrix certificate.
[[nodiscard]] std::optional<Certified> try_recurrence(const TransitionValues& t);
[[nodiscard]] SolveResult solve_stage(const TransitionValues& t, HighsBackend& backend, MatrixScratch& scratch);
/// Return unresolved count, or -1 on invalid children/environment.
std::int64_t solve_recurrence_chunk(std::int64_t n, const ProfileId* checkers,
    const ProfileId* droppers, double* values, std::uint8_t* kinds,
    std::int64_t profile_count, const ChildId* success, const ChildId* failure,
    const double* revival);
} //namespace dth
