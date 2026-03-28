import torch

from src.model_wrapper import CausalLMWrapper
from src.intervention import SAEIntervention


def main():
    llm = CausalLMWrapper(model_name="Qwen/Qwen2.5-0.5B-Instruct")
    llm.load()

    intervention = SAEIntervention(
        llm_wrapper=llm,
        checkpoint_path="artifacts/sae_checkpoint.pt",
        device="cpu",
    )
    intervention.load_sae()

    activation_matrix = torch.load("data/processed/activations.pt")
    intervention.compute_feature_max_values(activation_matrix)

    prompt = "Who is Lionel Messi in football?"

    baseline = llm.generate(
        prompt=prompt,
        max_new_tokens=30,
        do_sample=False,
    )

    clamped = intervention.generate_with_clamped_feature(
        prompt=prompt,
        feature_index=10,
        clamp_multiplier=10.0,   # means: 10x the max observed value of this feature
        max_new_tokens=30,
        do_sample=False,
    )

    print("BASELINE OUTPUT")
    print("-" * 80)
    print(baseline["generated_text"])

    print("\nCLAMPED OUTPUT")
    print("-" * 80)
    print(clamped["generated_text"])

    print("\nINTERVENTION INFO")
    print("-" * 80)
    print(f"Feature index: {clamped['feature_index']}")
    print(f"Clamp multiplier: {clamped['clamp_multiplier']}")
    print(f"Feature max value: {clamped['feature_max_value']:.6f}")
    print(f"Effective clamped value: {clamped['effective_clamped_value']:.6f}")
    print(f"Hook layer index: {clamped['hook_layer_index']}")
    print(f"Hook layer name: {clamped['hook_layer_name']}")

    if clamped["original_activations"] is not None and clamped["modified_activations"] is not None:
        print("\nActivation tensors captured successfully.")
        print(f"Original activations shape: {clamped['original_activations'].shape}")
        print(f"Modified activations shape: {clamped['modified_activations'].shape}")


if __name__ == "__main__":
    main()