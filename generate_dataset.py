from src.model_wrapper import CausalLMWrapper
from src.data_generator import ActivationDatasetGenerator


def main():
    llm = CausalLMWrapper(model_name="Qwen/Qwen2.5-0.5B-Instruct")
    llm.load()

    print("Model loaded successfully.")
    print(f"Model name: {llm.model_name}")
    print(f"Device: {llm.device}")
    print(f"Loaded: {llm.is_loaded()}")

    prompts = [
        "Who won the FIFA World Cup in 2022?",
        "Explain the offside rule in soccer in simple terms.",
        "What does a striker do in football?",
        "What is the role of a goalkeeper in soccer?",
        "Describe the job of a central defender in a football team.",
        "What does a midfielder do during a soccer match?",
        "Explain what a winger does in football.",
        "What is a penalty kick in soccer?",
        "What is a corner kick in football?",
        "What is a free kick in soccer?",
        "What happens when a player gets a red card in football?",
        "What happens when a player gets a yellow card in soccer?",
        "Explain what extra time means in football.",
        "What is a penalty shootout in soccer?",
        "What does possession mean in football?",
        "What is pressing in soccer tactics?",
        "Explain what counterattacking means in football.",
        "What is a formation in soccer?",
        "What does a 4-3-3 formation mean in football?",
        "What does a 4-4-2 formation mean in soccer?",
        "What is tiki-taka in football?",
        "What is a clean sheet in soccer?",
        "What is a hat-trick in football?",
        "What is an assist in soccer?",
        "What does it mean to dribble past a defender in football?",
        "What is a through ball in soccer?",
        "What is a cross in football?",
        "What is a volley in soccer?",
        "What is a header in football?",
        "What is VAR in soccer?",
        "Name three famous soccer players and describe them briefly.",
        "Who is Lionel Messi and why is he famous in football?",
        "Who is Cristiano Ronaldo and why is he important in soccer?",
        "Who is Kylian Mbappé in football?",
        "Who is Erling Haaland in soccer?",
        "What is FC Barcelona known for in football history?",
        "What is Real Madrid famous for in soccer?",
        "What is Manchester City known for in football?",
        "What is Liverpool known for in soccer history?",
        "What is the UEFA Champions League?",
        "What is the English Premier League?",
        "What is La Liga in football?",
        "What is the FIFA World Cup?",
        "Describe a dramatic last-minute goal in a soccer match.",
        "Describe a goalkeeper making an important save in football.",
        "Describe a team scoring from a counterattack in soccer.",
        "Describe a defender blocking a dangerous shot in football.",
        "Describe fans celebrating a goal in a soccer stadium.",
        "Describe a coach giving tactical instructions at halftime in football.",
        "Why is teamwork important in soccer?",
    ]

    generator = ActivationDatasetGenerator(llm)

    dataset = generator.build_and_save_dataset(
        prompts=prompts,
        output_dir="data/processed",
        max_new_tokens=20,
        do_sample=False,
    )

    print("\nDataset generation successful.")
    print(f"Number of prompts: {dataset['num_prompts']}")
    print(f"Number of token-level examples: {dataset['num_examples']}")
    print(f"Hidden size: {dataset['hidden_size']}")
    print(f"Activation matrix shape: {dataset['activation_matrix'].shape}")

    print("\nFirst 5 metadata rows:")
    for row in dataset["metadata"][:5]:
        print(row)

    print("\nSaved files:")
    print("data/processed/activations.pt")
    print("data/processed/metadata.json")


if __name__ == "__main__":
    main()