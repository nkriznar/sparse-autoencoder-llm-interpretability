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
        # --- Original Rules & Roles ---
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
        
        # --- Original Players & Clubs ---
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
        
        # --- Original Scenarios ---
        "Describe a dramatic last-minute goal in a soccer match.",
        "Describe a goalkeeper making an important save in football.",
        "Describe a team scoring from a counterattack in soccer.",
        "Describe a defender blocking a dangerous shot in football.",
        "Describe fans celebrating a goal in a soccer stadium.",
        "Describe a coach giving tactical instructions at halftime in football.",
        "Why is teamwork important in soccer?",

        # --- Extensively Added Rules & Fundamentals ---
        "What is the advantage rule in soccer?",
        "How large is a standard professional football pitch?",
        "Explain the role of a defensive midfielder.",
        "What does a full-back do in a standard soccer formation?",
        "Explain the 'false nine' tactical role.",
        "What happens if a match ends in a draw during a knockout tournament?",
        "Describe the responsibilities of the soccer referee.",
        "What are linesmen (assistant referees) responsible for?",
        "Why are studded cleats worn by soccer players?",
        "How long does a standard professional soccer match last?",
        "What is stoppage time or injury time in football?",
        "What constitutes a foul in the penalty box?",
        "Explain the concept of an indirect free kick.",
        "What happens after a ball goes out of bounds on the sideline?",

        # --- Extensively Added Teams & Rivalries ---
        "Why is the rivalry between Real Madrid and FC Barcelona called El Clásico?",
        "What is the history of Manchester United Football Club?",
        "Describe the significance of Bayern Munich in European soccer.",
        "What is Arsenal Football Club famous for?",
        "Who are Juventus FC and what is their domestic dominance like?",
        "What is Paris Saint-Germain (PSG) known for in modern football?",
        "Describe the North London Derby between Arsenal and Tottenham.",
        "What is the significance of the Milan Derby (Derby della Madonnina)?",
        "Describe the history of Chelsea FC.",
        "Who has won the most English Premier League titles?",
        "What is the Serie A league in Italy known for tactically?",
        "Explain the history of the Bundesliga in Germany.",
        "What is the Copa Libertadores competition?",
        "Explain what makes the Copa America so competitive.",

        # --- Extensively Added Players & Icons ---
        "Who is Diego Maradona and why is he a football legend?",
        "Explain the legacy of Pelé in the history of soccer.",
        "Who is Neymar Jr and what is his playing style?",
        "What made Zinedine Zidane one of the best midfielders?",
        "Describe the impact of Johan Cruyff on French and global football.",
        "Who is Ronaldinho and what makes his dribbling unique?",
        "Who is Kevin De Bruyne and what is his role at Manchester City?",
        "Describe the defensive prowess of Sergio Ramos.",
        "Who is Luka Modrić and how does he orchestrate the midfield?",
        "Who was the top goalscorer in the 2018 World Cup?",
        "Describe Wayne Rooney's legendary career at Manchester United.",
        "What makes Virgil van Dijk a famously aggressive defender?",
        "Describe Manuel Neuer's impact as a modern center-back.",

        # --- Tactics & Analytical Scenarios ---
        "What is parked-the-bus meant to describe in football tactics?",
        "Describe the implementation of the high press.",
        "What does 'playing out from the back' entail?",
        "Why are inverted wingers used heavily in modern soccer?",
        "Describe the 'catenaccio' defensive tactical system used by Italy.",
        "What are the physical demands of playing box-to-box midfielder?",
        "Describe what it means to overlap as a full-back.",
        "How does a team effectively execute an offside trap?",
        "Analyze the importance of wing-backs in a 5-3-2 formation.",
        "What happens during the January transfer window?",
        "Explain how the away goals rule used to work in the Champions League.",
        "Describe the intense emotion of a UEFA Champions League Final.",
        "What happens physically to players during 120 minutes of football?",
        "How is youth development structured in European football academies?",
        "Describe the tactical adjustments a coach makes when reduced to 10 men.",
        "What is the 'Golden Boot' award in European football?"
    ]

    generator = ActivationDatasetGenerator(llm)

    dataset = generator.build_and_save_dataset(
        prompts=prompts,
        output_dir="data/processed",
        max_new_tokens=100,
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