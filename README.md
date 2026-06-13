# The Illusion of Massive Data: Social Desirability Bias Simulator

This repository contains a Python script that mathematically proves the epistemic crisis of big data—namely, **"False Stability"** and **"The Violence of Absolute Numbers"**—through Monte Carlo simulations scaling up to one billion individuals ($N=10^9$).

It quantifies how the fundamental premise of modern data science—"a larger sample size brings us closer to the truth (Law of Large Numbers)"—collapses the moment "Social Desirability Bias" (conformity/*sontaku*: $v_2$) intervenes in the data generation process, demonstrating the necessity of "Informational Health Checkups."

## 📌 Background

In our data-driven society, we tend to believe that the "precise averages" derived from massive datasets represent objective truth. However, when peer pressure or social desirability bias influences respondents' decision-making, massive data no longer reflects the truth; instead, it morphs into **a laundering mechanism that transforms a "distorted consensus" into mathematical truth**.

The scripts in this project prove the following fatal paradoxes:

1. **Convergence to False Stability**: Maximizing $N$ eliminates the standard error, but it converges onto a "bias-contaminated average" rather than the truth.
2. **The Violence of Absolute Numbers**: The statistical reduction of data into percentages structurally renders a 5% minority out of 1 billion people—effectively the "screams of 50 million individuals"—invisible as mere noise.

## 🧮 Mathematical Model

An individual's final utility $U$ is defined as a linear combination of their intrinsic "true utility" and their extrinsic "social desirability utility," and the choice probability is calculated via the Softmax function.

$$U_{total} = (1 - v_2)U_{true} + v_2U_{target}$$

* $v_2$: The weight of social desirability (conformity). 0 represents complete honesty, and 1 represents complete social conformity.
* $\beta$: Inverse temperature coefficient (certainty). Controls the sensitivity/sharpness of the Softmax function.
* Computational Approach: Instead of simulating individual agents, it employs $O(1)$ sampling based on the Multinomial Distribution, enabling giga-scale calculations in standard computing environments.

## 📊 Outputs

Executing the script creates a `massive_scale_results` directory containing the following high-resolution graphs (PNGs) and raw data (CSVs):

* **Fig 1: Convergence to False Stability (Violin Plot)**
* Visualizes the process where, as $N$ expands from $10^3$ to $10^9$, distributional fluctuations disappear, converging with extreme precision onto a "false consensus" completely detached from the truth.


* **Fig 2: The Violence of Absolute Numbers (Log-Log Plot)**
* A graph illustrating how an enormous absolute number of SOS signals (tens of millions) is hidden behind "Rating 1 (warning signal)," which is often dismissed as a mere anomaly or outlier when $N=10^9$.



## 🚀 Usage

This code is optimized to run on **Google Colaboratory**.

1. Upload `massive_scale_sim.py` (or the Jupyter Notebook `.ipynb` file) to Google Colab.
2. Run all cells.
3. Once calculations are complete, a `massive_scale_simulation_archive.zip` file containing the graphs and CSVs will automatically download.

### Note on Local Execution

When running in a local Python environment (e.g., VSCode, JupyterLab), please disable the Colab-specific modules.
By commenting out `from google.colab import files` at the top of the script and `files.download(...)` at the bottom, the ZIP file will be generated in your current working directory.

```bash
# Install dependencies
pip install -r requirements.txt

# Run the script
python massive_scale_sim.py

```
