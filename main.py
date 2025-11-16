# main.py
from preprocessing.data_preprocessing import preprocess_data
from models.baseline_model import train_baseline
from optimization.pso_optimizer import pso_optimize
from models.optimized_model import train_optimized

def run_pipeline():
    print("Step 1: Preprocess data")
    preprocess_data()
    print("Step 2: Train baseline model")
    train_baseline()
    print("Step 3: Run PSO optimization")
    pso_optimize(pop_size=12, iters=12, n_jobs=3)
    print("Step 4: Train optimized model")
    train_optimized()
    print("Pipeline finished.")

if __name__ == "__main__":
    run_pipeline()
