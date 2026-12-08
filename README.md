# BC Ferry Vehicle Boarding Simulation

![BC Ferry capacity allocation and dynamic reallocation model](<BC Ferry Simulator.png>)

This project uses a Monte Carlo simulation to estimate how early reserved and drive-up vehicles should arrive at a BC ferry terminal to achieve a target probability of boarding a sailing.

The model varies reservation on-time check-in probability and drive-up arrival rates, then identifies the latest arrival time for which boarding probability meets a configured target.

## Key Features

- Models reserved and drive-up vehicle arrivals and boarding
- Calculates boarding probability for each arrival time before departure
- Finds the arrival time that meets a configurable target probability
- Compares Monte Carlo simulation results with theoretical probabilities
- Generates a heatmap for check-in probability and drive-up arrival rate combinations
- Releases unused reserved spaces to the drive-up queue at the reservation check-in cutoff

## Analysis Results

The default simulation parameters are:

| Parameter | Default |
|---|---:|
| Vessel capacity | 350 vehicles |
| Reservation allocation | 70% (245 vehicles) |
| Drive-up allocation | 105 vehicles |
| Reserved vehicle on-time check-in probability | 85% |
| Drive-up arrival rate | 120 vehicles/hour |
| Reserved pre-check-in window | 60 to 30 minutes before departure |
| Drive-up pre-check-in window | Starts 120 minutes before departure |
| Reservation check-in cutoff | 30 minutes before departure |
| Target boarding probability | 90% |

### Boarding Probability by Arrival Time

Boarding probability generally decreases as departure approaches because more vehicles may be waiting ahead of the target vehicle. At the reservation check-in cutoff, 30 minutes before departure, unused reserved spaces are released to the drive-up queue.

![Boarding probability by arrival time](BC_Ferry_Result.png)

The dashed orange curve shows theoretical values derived from probability distributions, while the blue curve shows Monte Carlo simulation results. The red dashed line represents the 90% target, and the green dashed line represents the latest tested arrival time meeting the target.

### Heatmap of Recommended Arrival Times

Each heatmap value is shown as `theory (simulation)`. The value represents the latest tested arrival time, in minutes before departure, that achieves the target boarding probability.

![Check-in probability and arrival-rate heatmap](BC_Ferry_Time_Table.png)

Key interpretations include:

- Higher reservation on-time check-in probability allows vehicles to arrive later while maintaining the target boarding probability.
- Lower drive-up arrival rates provide more flexibility for later arrivals.
- High drive-up arrival rates or low reservation check-in rates may require arriving 60 minutes or more before departure.
- The close agreement between theoretical and simulated values supports the consistency of the model.

## Model Overview

1. The vessel capacity is fixed at 350 vehicle spaces.
2. 70% of the capacity is allocated to reservations and the remainder to drive-up vehicles.
3. Reserved vehicles check in independently before the cutoff. Each vehicle has an on-time check-in probability of `p_ontime`.
4. Drive-up arrivals follow a Poisson process with an arrival rate of `lambda_u` vehicles per hour.
5. Before the check-in cutoff, arrived reserved vehicles occupy reserved spaces.
6. Reserved vehicles arriving after the cutoff join the drive-up queue.
7. Boarding probability is calculated from the remaining capacity after vehicles ahead of the target vehicle are counted.
8. The default example uses 100,000 Monte Carlo trials and a 90% boarding target.

The theoretical result uses a binomial distribution for reservation check-ins and a Poisson distribution for drive-up arrivals. Late reservation arrivals after the cutoff are assumed to be uniformly distributed across the cutoff-to-departure interval.

## Usage

### 1. Install dependencies

```bash
python -m pip install numpy matplotlib scipy
```

### 2. Run the simulation

From the repository root, run:

```bash
python BC_Ferry_Sim.py
```

The program displays:

- A boarding probability chart for each arrival time before departure
- A heatmap of check-in probability and drive-up arrival rate combinations
- Average queue and arrival metrics in the console

## Configuration

The simulation parameters are defined in the `main()` function in `BC_Ferry_Sim.py`.

```python
capacity = 350
reservation_share = 0.70
p_ontime = 0.85
lambda_u = 120
prechecking_minutes_r = 30
prechecking_minutes_u = 90
cutoff_minutes = 30
trials = 100_000
target = 0.90
seed = 0
```

The heatmap ranges and intervals can be adjusted with:

```python
p_ontime_values = np.linspace(0.60, 1.00, 9)
lambda_u_values = np.arange(100, 201, 10)
heatmap_trials = 5_000
```

## Repository Files

| File | Description |
|---|---|
| [`BC_Ferry_Sim.py`](BC_Ferry_Sim.py) | Monte Carlo simulation, theoretical probability calculation, and visualizations |
| [`BC Ferry Simulator.png`](<BC Ferry Simulator.png>) | Diagram of ferry capacity allocation and dynamic reallocation |
| [`BC_Ferry_Result.png`](BC_Ferry_Result.png) | Boarding probability chart by arrival time |
| [`BC_Ferry_Time_Table.png`](BC_Ferry_Time_Table.png) | Recommended arrival-time heatmap |
| [`BCFerry_A1_Poster_final.pdf`](BCFerry_A1_Poster_final.pdf) | Project analysis poster |

## Limitations

- The model assumes that every vehicle occupies exactly one vessel space.
- It does not model vehicle types, vessel size, or lane-assignment priority.
- Seasonal demand variation and route-specific traffic conditions are not included.
- Heatmap values are Monte Carlo estimates and may vary slightly with the random seed or number of trials.
- Results are a decision-support simulation and do not replace actual ferry reservation rules or on-site operating instructions.
