import torch

from src.model_wrapper import CausalLMWrapper, get_default_device
from src.intervention import SAEIntervention

def main():
    llm = CausalLMWrapper(model_name="Qwen/Qwen2.5-0.5B-Instruct")
    llm.load()

    intervention = SAEIntervention(
        llm_wrapper=llm,
        checkpoint_path="artifacts/sae_checkpoint.pt",
        device=get_default_device(),
    )
    intervention.load_sae()

    activation_matrix = torch.load("data/processed/activations.pt", map_location="cpu").to(intervention.device)
    intervention.compute_feature_max_values(activation_matrix)

    # ── Experiment 1: Champions League → Cristiano Ronaldo injection ──────
    # Feature 1625 encodes the "Famous Footballer Identity" concept.
    # Top-10 activating tokens: Cristiano, Ky(lian), (Haal)uer, (Ney)mar, (Haal)and, Messi, (D)ijk, Ronaldo...
    # Baseline correctly describes the competition; clamping hijacks it to talk about Ronaldo's trophies.
    prompt_1 = "What is the Champions League?"
    feature_1 = 1625
    multiplier_1 = 8.0

    baseline_1 = llm.generate(prompt=prompt_1, max_new_tokens=40, do_sample=False)
    clamped_1 = intervention.generate_with_clamped_feature(
        prompt=prompt_1, feature_index=feature_1,
        clamp_multiplier=multiplier_1, max_new_tokens=40, do_sample=False,
    )

    # ── Experiment 2: Arsenal FC → Lionel Messi injection ─────────────────
    # Feature 1134 encodes the "Player/Superstar Identity" concept.
    # Top-10 activating tokens: Messi, (Ney)mar, Lionel, Liverpool, (Haal)and, London, Ramos, soccer...
    # Clamping forces the model to hallucinate that Messi is the answer.
    prompt_2 = "Who is the greatest player in Arsenal FC history?"
    feature_2 = 1134
    multiplier_2 = 4.0

    baseline_2 = llm.generate(prompt=prompt_2, max_new_tokens=40, do_sample=False)
    clamped_2 = intervention.generate_with_clamped_feature(
        prompt=prompt_2, feature_index=feature_2,
        clamp_multiplier=multiplier_2, max_new_tokens=40, do_sample=False,
    )

    # ── Print Results ─────────────────────────────────────────────────────
    print("=" * 80)
    print("EXPERIMENT 1: Champions League → Footballer Identity Feature")
    print("=" * 80)
    print(f"\nPrompt: \"{prompt_1}\"")
    print(f"\nBASELINE OUTPUT")
    print("-" * 80)
    print(baseline_1["generated_text"])
    print(f"\nCLAMPED OUTPUT (Feature {feature_1} at {multiplier_1}x)")
    print("-" * 80)
    print(clamped_1["generated_text"])
    print(f"\nIntervention: Feature {clamped_1['feature_index']}, "
          f"max={clamped_1['feature_max_value']:.4f}, "
          f"effective={clamped_1['effective_clamped_value']:.4f}")

    print("\n" + "=" * 80)
    print("EXPERIMENT 2: Arsenal FC → Superstar Identity Feature")
    print("=" * 80)
    print(f"\nPrompt: \"{prompt_2}\"")
    print(f"\nBASELINE OUTPUT")
    print("-" * 80)
    print(baseline_2["generated_text"])
    print(f"\nCLAMPED OUTPUT (Feature {feature_2} at {multiplier_2}x)")
    print("-" * 80)
    print(clamped_2["generated_text"])
    print(f"\nIntervention: Feature {clamped_2['feature_index']}, "
          f"max={clamped_2['feature_max_value']:.4f}, "
          f"effective={clamped_2['effective_clamped_value']:.4f}")

    # Activation tensor diagnostics
    if clamped_1["original_activations"] is not None:
        print("\n" + "=" * 80)
        print("ACTIVATION DIAGNOSTICS")
        print("=" * 80)
        print(f"Original activations shape: {clamped_1['original_activations'].shape}")
        print(f"Modified activations shape: {clamped_1['modified_activations'].shape}")


if __name__ == "__main__":
    main()