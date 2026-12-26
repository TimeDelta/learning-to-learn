"""Task 1: smallest scale at which the script's VAE fails to return a memorized rule (default settings)."""
import sys
from harness import *  # noqa: F401,F403
from harness import run, print_result

which = sys.argv[1] if len(sys.argv) > 1 else "one"
if which == "one":
    result, _ = run("baseline_1graph_sgd_200ep", ["sgd"], epochs=200, samples=20, verbose=False)
    print_result(result, per_graph=True)
elif which == "three":
    result, _ = run("baseline_3graphs_200ep", ["sgd", "sign_sgd", "momentum"], epochs=200, samples=20, verbose=False)
    print_result(result, per_graph=True)
elif which == "ten":
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    names = ["sgd", "sign_sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw", "adabelief", "lion"]
    result, _ = run(f"baseline_10graphs_{epochs}ep", names, epochs=epochs, samples=5, verbose=False)
    print_result(result, per_graph=True)
