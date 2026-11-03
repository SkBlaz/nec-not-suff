PRETTY = {
    'gpt2': 'GPT-2 small',
    'gpt2-medium': 'GPT-2 medium',
    'EleutherAI/pythia-160m': 'Pythia-160M',
    'EleutherAI/pythia-410m': 'Pythia-410M',
    'EleutherAI/pythia-1.4b': 'Pythia-1.4B',
    'unsloth/Llama-3.2-1B': 'Llama-3.2-1B',
    'allenai/OLMo-1B-hf': 'OLMo-1B',
    'Zyphra/Zamba2-1.2B': 'Zamba2-1.2B',
    'NousResearch/Meta-Llama-3-8B': 'Llama-3-8B',
    'Qwen/Qwen2.5-7B': 'Qwen2.5-7B',
    'mistralai/Mistral-7B-v0.1': 'Mistral-7B',
}


def pretty_model(name: str) -> str:
    return PRETTY.get(name, name.split('/')[-1])
