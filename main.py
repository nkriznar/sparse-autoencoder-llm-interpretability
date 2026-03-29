import argparse
import subprocess
import sys
import os

def main():
    parser = argparse.ArgumentParser(
        description="Sparse Autoencoder for LLM Interpretability (Main Pipeline Interface)"
    )
    
    parser.add_argument(
        "step",
        choices=["generate", "train", "inspect", "clamp", "cluster"],
        help="Which step of the pipeline to execute (generate, train, inspect, clamp, or cluster)"
    )
    
    args = parser.parse_args()
    
    # Map step arguments to their corresponding execution scripts
    script_map = {
        "generate": "generate_dataset.py",
        "train": "train_sae.py",
        "inspect": "inspect_features.py",
        "clamp": "clamp_feature.py",
        "cluster": "cluster_features.py"
    }
    
    target_script = script_map[args.step]
    
    # Ensure we run from the project root correctly
    project_root = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(project_root, target_script)
    
    print(f"🎬 Executing Pipeline Step: {args.step.upper()}")
    print(f"📄 Script executing: {script_path}\n{'-'*50}")
    
    # Execute the chosen script, passing through the current python executable
    try:
        subprocess.run([sys.executable, script_path], check=True)
        print(f"\n{'-'*50}\n✅ Successfully completed pipeline step: {args.step}")
    except subprocess.CalledProcessError as e:
        print(f"\n{'-'*50}\n❌ Error executing script: {target_script}. See traceback above.")
        sys.exit(e.returncode)

if __name__ == "__main__":
    main()
