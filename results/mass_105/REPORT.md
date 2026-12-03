# Fresh episodes at 1.05 kg

Each controller began with a 10 mm gap and a 1.00 ± 0.10 kg mass belief. All three completed eight commands, observed a measurable push, and retained the true mass after every command. Physical cost sums the eight executed commands and excludes the information reward.

| Information weight | First push | Mass update commands | Final estimate ± radius (kg) | Realized physical cost | Fixed-command recovery | Largest allowance disagreement |
|---:|---:|:---|---:|---:|:---|---:|
| [0](weight_0/commands.csv) | 8 | 8 | 1.047562963 ± 0.033372249 | 0.000125140812 | None | 0.984896% |
| [0.03](weight_0.03/commands.csv) | 7 | 7 | 1.047759678 ± 0.011168450 | 0.000435533499 | 1, 2, 3, 4, 5, 7 | 0.672764% |
| [0.1](weight_0.1/commands.csv) | 5 | 5, 7 | 1.048441436 ± 0.009792694 | 0.002204021656 | 2, 5 | 0.853613% |

Each weight links to its eight-command record. Across the 24 accepted actions, the largest planner–SLS allowance disagreement was 0.984896%, within the 1% limit. In these episodes, weight 0.1 learned earliest and finished with the smallest mass interval and the highest physical cost.

The weight 0.03 episode resumed after command 4 at 0.08 s. Command 5 used the saved observation, mass belief, and previous command. Its eight-command record counts each execution once. [Combined run log](weight_0.03/run.log)

[Summary at full precision](summary.csv) · [Learning and cost by command](learning_and_cost.csv) · [1.05 kg figure](comparison.png) · [Two-mass comparison](../two_mass_comparison.png)
