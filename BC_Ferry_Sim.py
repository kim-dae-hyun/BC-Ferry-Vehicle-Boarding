"""Monte Carlo model for reserved and drive-up vehicles on one ferry sailing.

Edit all simulation settings in main(). Vehicles each occupy one space. Arrival
drive-up counts follow a Poisson process and reservation check-ins use a
binomial model. At reservation check-in cutoff,
unused reserved spaces are released to the drive-up queue.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import binom, poisson
from time import perf_counter


def simulate_time_row(minutes_before_departure, p_ontime, lambda_u, capacity,
                      reservation_share, prechecking_minutes_r,
                      prechecking_minutes_u,
                      cutoff_minutes, trials, seed):
    """Simulate one arrival-time row; all returned metrics use the same trials."""
    if not 0 <= minutes_before_departure <= prechecking_minutes_u + cutoff_minutes:
        raise ValueError("arrival time must be inside the modeled window")
    if not 0 <= p_ontime <= 1 or lambda_u < 0:
        raise ValueError("p_ontime must be between 0 and 1 and lambda_u non-negative")
    if not 0 < reservation_share < 1:
        raise ValueError("reservation_share must be between 0 and 1")

    rng = np.random.default_rng(seed)
    reserved_spaces = int(round(capacity * reservation_share))
    before_cutoff = minutes_before_departure >= cutoff_minutes

    # Every allocated reservation is sold; each holder checks in by cutoff
    # independently with probability p_ontime.
    timely_reserved = rng.binomial(reserved_spaces, p_ontime, trials)
    late_reserved_total = reserved_spaces - timely_reserved
    elapsed_reserved = min(prechecking_minutes_r, max(
        0, prechecking_minutes_r + cutoff_minutes - minutes_before_departure
    ))
    reserved_so_far = rng.binomial(
        timely_reserved, elapsed_reserved / prechecking_minutes_r, trials
    ) if prechecking_minutes_r > 0 else timely_reserved
    reserved_loaded = timely_reserved
    released_reserved = reserved_spaces - reserved_loaded

    # Drive-up vehicles already in line ahead of the tagged vehicle.
    elapsed_driveup = max(
        0, prechecking_minutes_u + cutoff_minutes - minutes_before_departure
    )
    driveup_ahead = rng.poisson(lambda_u * elapsed_driveup / 60, trials)

    # Reservation holders who arrive after cutoff join the drive-up queue.
    if minutes_before_departure >= cutoff_minutes or cutoff_minutes <= 0:
        late_reserved_ahead = np.zeros(trials, dtype=int)
    else:
        late_reserved_ahead = rng.binomial(
            late_reserved_total,
            (cutoff_minutes - minutes_before_departure) / cutoff_minutes,
        )

    vehicles_ahead = driveup_ahead + late_reserved_ahead
    driveup_capacity = capacity - reserved_loaded
    boards = vehicles_ahead < driveup_capacity
    driveup_spaces_left = np.maximum(0, driveup_capacity - vehicles_ahead)

    if before_cutoff:
        reserved_spaces_left = np.maximum(0, reserved_spaces - reserved_so_far)
        reserved_arrivals_for_row = reserved_so_far
    else:
        reserved_spaces_left = np.zeros(trials)
        reserved_arrivals_for_row = timely_reserved + late_reserved_ahead

    return {
        "avg_reserved_arrived": float(np.mean(reserved_arrivals_for_row)),
        "avg_driveup_arrived": float(np.mean(driveup_ahead)),
        "avg_reserved_left": float(np.mean(reserved_spaces_left)),
        "avg_driveup_left": float(np.mean(driveup_spaces_left)),
        "avg_released_reserved": float(np.mean(released_reserved)),
        "boarding_probability": float(np.mean(boards)),
    }


def latest_arrival_meeting_target(p_ontime, lambda_u, capacity,
                                 reservation_share, prechecking_minutes_r,
                                 prechecking_minutes_u, cutoff_minutes,
                                 trials, seed, target):
    """Find the latest 1-minute-grid arrival with boarding probability >= target."""
    max_lead = prechecking_minutes_u + cutoff_minutes
    for lead in range(0, max_lead + 1):
        result = simulate_time_row(
            lead, p_ontime, lambda_u, capacity, reservation_share,
            prechecking_minutes_r, prechecking_minutes_u,
            cutoff_minutes, trials, seed + lead,
        )
        if result["boarding_probability"] >= target:
            return lead
    return np.nan


def theoretical_boarding_probability(minutes_before_departure, p_ontime,
                                     lambda_u, capacity, reservation_share,
                                     prechecking_minutes_u, cutoff_minutes):
    """Exact boarding probability under the simulation's arrival assumptions."""
    reserved_spaces = int(round(capacity * reservation_share))
    reserved_counts = np.arange(reserved_spaces + 1)
    reserved_probabilities = binom.pmf(reserved_counts, reserved_spaces, p_ontime)
    driveup_mean = lambda_u * max(
        0, prechecking_minutes_u + cutoff_minutes - minutes_before_departure
    ) / 60
    if minutes_before_departure >= cutoff_minutes or cutoff_minutes <= 0:
        available_before_tagged = capacity - 1 - reserved_counts
        return float(np.sum(
            reserved_probabilities * poisson.cdf(available_before_tagged, driveup_mean)
        ))

    # After cutoff, late reservation holders join the drive-up queue. Assume
    # their arrival times are uniform over the cutoff-to-departure interval.
    late_fraction = (cutoff_minutes - minutes_before_departure) / cutoff_minutes
    late_counts = np.arange(reserved_spaces + 1)
    timely_grid = reserved_counts[:, None]
    late_grid = late_counts[None, :]
    late_totals = reserved_spaces - timely_grid
    joint_probabilities = (
        reserved_probabilities[:, None]
        * binom.pmf(late_grid, late_totals, late_fraction)
    )
    valid = late_grid <= late_totals
    remaining_spaces = capacity - 1 - timely_grid - late_grid
    return float(np.sum(
        joint_probabilities * poisson.cdf(remaining_spaces, driveup_mean) * valid
    ))


def theoretical_latest_arrival(p_ontime, lambda_u, capacity,
                              reservation_share, prechecking_minutes_u,
                              cutoff_minutes, target):
    """Find latest safe arrival across the full modeled 0-to-120 minute range."""
    for lead in range(0, prechecking_minutes_u + cutoff_minutes + 1):
        boarding_probability = theoretical_boarding_probability(
            lead, p_ontime, lambda_u, capacity, reservation_share,
            prechecking_minutes_u, cutoff_minutes,
        )
        if boarding_probability >= target:
            return lead
    return np.nan


def main():
    # Edit all simulation parameters here.
    capacity = 350
    reservation_share = 0.70
    p_ontime = 0.85       # probability reserved vehicles check in by cutoff
    lambda_u = 120       # drive-up arrivals per hour
    prechecking_minutes_r = 30  # arrival window from 60 to 30 min before departure
    prechecking_minutes_u = 90  # drive-up window starts 120 min before departure
    cutoff_minutes = 30
    trials = 100_000
    target = 0.90
    seed = 0
    p_ontime_values = np.linspace(0.60, 1.00, 9)  # X axis, 60% through 100%
    lambda_u_values = np.arange(100, 201, 10)  # heatmap Y axis, vehicles/hour
    heatmap_trials = 5_000

    reserved_allocation = round(capacity * reservation_share)
    base_unreserved = capacity - reserved_allocation

    print(f"Capacity: {capacity} vehicle spaces; reservation allocation: "
          f"{reservation_share:.0%} ({reserved_allocation} vehicles)")
    print(f"Reserved arrival window: {prechecking_minutes_r} min before cutoff; "
          f"cutoff is {cutoff_minutes} min before departure")
    print(f"Drive-up arrival window starts {prechecking_minutes_u + cutoff_minutes} "
          f"min before departure")
    print(f"On-time reservation probability={p_ontime:.0%}, Lambda_u={lambda_u:g}/hour; "
          f"target={target:.0%}\n")
    print(f"{'Time before dep.':>17} {'Avg res. arrived':>17} "
          f"{'Avg drive-up arrived':>20} {'Reserved left/alloc':>19} "
          f"{'Unres left/(105+released)':>27} {'Tagged drive-up boards':>23}")

    results = []
    max_lead = prechecking_minutes_u + cutoff_minutes
    leads = list(range(0, max_lead + 1))

    for lead in leads:
        row = simulate_time_row(
            lead, p_ontime, lambda_u, capacity, reservation_share,
            prechecking_minutes_r, prechecking_minutes_u,
            cutoff_minutes, trials, seed + lead,
        )
        probability = row["boarding_probability"]
        results.append((lead, probability))
        print(f"{lead:>14} min {row['avg_reserved_arrived']:>16.1f} "
              f"{row['avg_driveup_arrived']:>19.1f} "
              f"{row['avg_reserved_left']:>8.1f}/{reserved_allocation:<8.0f} "
              f"{row['avg_driveup_left']:>7.1f}/({base_unreserved:.0f}+"
              f"{row['avg_released_reserved']:.1f}) "
              f"{probability:>22.1%}")

    qualifying = [lead for lead, probability in results if probability >= target]
    recommended_lead = min(qualifying) if qualifying else None
    if recommended_lead is not None:
        print(f"\nLatest arrival meeting the {target:.0%} target: "
              f"{recommended_lead} minutes before departure.")
    else:
        print(f"\nNo tested arrival time reached the {target:.0%} target.")

    minutes_before_departure = [lead for lead, _ in results]
    probabilities = [probability for _, probability in results]
    plt.figure(figsize=(9, 5))
    plt.plot(minutes_before_departure, probabilities, marker="o",
             label="Drive-up boarding probability")
    theory_leads = np.arange(0, max(minutes_before_departure) + 1)
    theory_probabilities = [
        theoretical_boarding_probability(
            lead, p_ontime, lambda_u, capacity, reservation_share,
            prechecking_minutes_u, cutoff_minutes,
        )
        for lead in theory_leads
    ]
    plt.plot(theory_leads, theory_probabilities, linestyle="--", linewidth=2,
             label="Theory (late reservations uniform after cutoff)")
    plt.axhline(target, color="tab:red", linestyle="--",
                label=f"Target ({target:.0%})")
    plt.axvline(cutoff_minutes, color="gray", linestyle=":",
                label=f"Reservation check-in cutoff ({cutoff_minutes} min)")
    if recommended_lead is not None:
        plt.axvline(recommended_lead, color="tab:green", linestyle="--",
                    label=f"Latest tested target time ({recommended_lead} min)")
    plt.xlabel("Arrival time before scheduled departure (minutes)", fontsize=15)
    plt.ylabel("Probability of boarding this sailing", fontsize=15)
    plt.title("BC Ferries drive-up vehicle boarding probability", fontsize=18)
    plt.tick_params(axis="both", labelsize=13)
    plt.ylim(0, 1.02)
    plt.xlim(0, max(minutes_before_departure))
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.tight_layout()
    # Display the probability chart before starting the heavier heatmap run.
    plt.show(block=False)
    plt.pause(0.1)

    # For each rate pair, record the latest arrival time that still reaches
    # the target boarding probability. NaN means the target was not reached.
    heatmap = np.full((len(lambda_u_values), len(p_ontime_values)), np.nan)
    theoretical_heatmap = np.full_like(heatmap, np.nan)
    print("Calculating hitmap", end="", flush=True)
    hitmap_start = perf_counter()
    for iy, rate_u in enumerate(lambda_u_values):
        for ix, probability_ontime in enumerate(p_ontime_values):
            theoretical_heatmap[iy, ix] = theoretical_latest_arrival(
                probability_ontime, rate_u, capacity, reservation_share,
                prechecking_minutes_u, cutoff_minutes, target,
            )
            heatmap[iy, ix] = latest_arrival_meeting_target(
                probability_ontime, rate_u, capacity, reservation_share,
                prechecking_minutes_r, prechecking_minutes_u,
                cutoff_minutes, heatmap_trials,
                seed + 100_000 + iy * len(p_ontime_values) + ix,
                target,
            )
            print(".", end="", flush=True)
        print(f" {iy + 1}/{len(lambda_u_values)} rows", flush=True)
    print(f"Hitmap calculation complete ({perf_counter() - hitmap_start:.1f} seconds).",
          flush=True)

    fig, ax = plt.subplots(figsize=(12, 7))
    # Map the 15–90 minute range; yellow is centered at 60 minutes.
    hitmap_cmap = LinearSegmentedColormap.from_list(
        "hitmap_15_90", [(0.0, "#2446a8"), (20 / 75, "#20a486"),
                         (45 / 75, "#ffe34d"), (1.0, "#c51b30")]
    )
    ax.imshow(
        heatmap, origin="lower", aspect="auto", interpolation="nearest",
        extent=[p_ontime_values[0] - 0.025, p_ontime_values[-1] + 0.025,
                lambda_u_values[0] - 5, lambda_u_values[-1] + 5],
        cmap=hitmap_cmap, vmin=15, vmax=90,
    )
    ax.set_xticks(p_ontime_values)
    ax.set_xticklabels([f"{p:.0%}" for p in p_ontime_values])
    ax.set_yticks(lambda_u_values)
    for iy, rate_u in enumerate(lambda_u_values):
        for ix, probability_ontime in enumerate(p_ontime_values):
            value = heatmap[iy, ix]
            if np.isfinite(value):
                theory_value = theoretical_heatmap[iy, ix]
                label = (f"{theory_value:.0f} ({value:.0f})"
                         if np.isfinite(theory_value) else f"— ({value:.0f})")
            else:
                label = "N/A"
            ax.text(probability_ontime, rate_u, label, ha="center", va="center",
                    color="black", fontsize=15, fontweight="bold")
    ax.set_xlabel("On-time reservation check-in probability", fontsize=14)
    ax.set_ylabel(r"Drive-up arrival rate, $\lambda_u$ (vehicles/hour)", fontsize=14)
    ax.set_title(f"Latest arrival achieving {target:.0%} boarding probability",
                 fontsize=16)
    ax.text(0.01, 1.01, "Cell: theory (simulation)", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=11)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(which="major", color="white", linewidth=0.4, alpha=0.5)
    fig.tight_layout()
    # Show both completed figures together instead of stopping after each one.
    plt.show()


if __name__ == "__main__":
    main()
