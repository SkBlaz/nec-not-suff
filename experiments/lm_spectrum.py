from __future__ import annotations
import argparse
import json
import os
import time
import numpy as np

from spectrum import semiseparable_spectrum, split_coherence


def fast_spectrum_and_coherence(A_np: np.ndarray, n_top: int, k_coh: int = 6,
                                 n_splits: int = 8) -> tuple[np.ndarray, dict]:
    s_top = semiseparable_spectrum(A_np, n_top=n_top, n_splits=n_splits)
    coh = split_coherence(A_np, k=k_coh, n_splits=n_splits)
    return s_top, coh


PROMPTS = [
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families, that he is considered the rightful property of some one or other of their daughters. My dear Mr. Bennet, said his lady to him one day, have you heard that Netherfield Park is let at last? Mr. Bennet replied that he had not. But it is, returned she; for Mrs. Long has just been here, and she told me all about it. Mr. Bennet made no answer. Do you not want to know who has taken it? cried his wife impatiently. You want to tell me, and I have no objection to hearing it. This was invitation enough. Why, my dear, you must know, Mrs. Long says that Netherfield is taken by a young man of large fortune from the north of England.",
    "The Apollo program, also known as Project Apollo, was the third United States human spaceflight program carried out by the National Aeronautics and Space Administration, which succeeded in preparing and landing the first humans on the Moon from 1968 to 1972. The program included six successful manned lunar landings, with the first being Apollo 11 in 1969 and the last in December 1972 with Apollo 17. The lunar surface samples returned to Earth weighed 382 kilograms. Apollo ran from 1961 to 1972, and was supported by the two-person Gemini program which ran concurrently with it from 1962 to 1966. Gemini missions developed some of the space-travel techniques that were necessary for the success of the Apollo missions. Apollo used Saturn family rockets as launch vehicles. The lunar landing was the climax, but the program produced major advances in fields ranging from electronics to telemetry, materials, and rocketry.",
    "In linear algebra, the singular value decomposition of a matrix is a factorization that generalizes the eigendecomposition of a square matrix to any rectangular matrix. The decomposition expresses any matrix as the product of three matrices: a unitary matrix, a rectangular diagonal matrix with non-negative real numbers on the diagonal, and another unitary matrix. The singular values are the square roots of the eigenvalues of the matrix multiplied by its transpose. The columns of the first unitary matrix and the rows of the third are called the left and right singular vectors, respectively. The singular value decomposition has many applications including matrix approximation by low-rank truncation, where one keeps only the largest singular values, providing the best low-rank approximation in both Frobenius and operator norm. This is the Eckart-Young theorem. The decomposition is computed efficiently with QR-based or Jacobi-based algorithms.",
    "def fibonacci(n):\n    if n < 0:\n        raise ValueError('n must be non-negative')\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n\ndef factorial(n):\n    if n < 0:\n        raise ValueError('n must be non-negative')\n    if n <= 1:\n        return 1\n    result = 1\n    for k in range(2, n + 1):\n        result = result * k\n    return result\n\ndef gcd(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return a\n\nfor i in range(10):\n    print(fibonacci(i), factorial(i), gcd(i, 12))\nprint('done')\nprint('done')\nprint('done')\n",
    "Alice has a red ball. Bob has a blue ball. Carol has a green ball. Dave has a yellow ball. Eve has a purple ball. Frank has a black ball. Grace has a white ball. Heidi has a pink ball. Ivan has an orange ball. Judy has a brown ball. The color of Alice's ball is red. The color of Bob's ball is blue. The color of Carol's ball is green. The color of Dave's ball is yellow. The color of Eve's ball is purple. The color of Frank's ball is black. The color of Grace's ball is white. The color of Heidi's ball is pink. The color of Ivan's ball is orange. The color of Judy's ball is brown. Reminder: Alice owns a red ball, Bob owns a blue ball, Carol owns a green ball, Dave owns a yellow ball, Eve owns a purple ball.",
    "Speaker A: I went to the market yesterday. Did you find what you needed? Speaker B: Yes, I bought tomatoes, lettuce, and cucumbers for the salad. Speaker A: That sounds like a good plan. Are you cooking dinner tonight? Speaker B: I think I will. Would you like to join me at six? Speaker A: I would love to. Should I bring anything? Speaker B: Maybe a bottle of wine and some bread. Speaker A: I have a chardonnay at home, would that work? Speaker B: Perfect. And I will make a tomato sauce with the tomatoes I bought. Speaker A: I will bring a baguette as well. Speaker B: Sounds wonderful. See you at six.",
    "The first prime numbers are 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163. The first square numbers are 1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225, 256, 289, 324, 361, 400. The first triangular numbers are 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136, 153, 171, 190, 210. The Fibonacci numbers are 0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233.",
    "BREAKING: Scientists at the laboratory have announced a new discovery in the field of quantum mechanics. The team observed an unexpected interaction pattern in their experimental setup, suggesting that current theoretical models may need revision. The findings will be published in next month's edition of the Journal of Physics. Further experiments are planned to confirm the result. The principal investigator, Dr. Aleksandar Petrović, said the team had spent two years preparing the apparatus before observing the effect. Independent groups in three different countries are now attempting to reproduce the result. If confirmed, the discovery could have implications for the development of quantum computing devices, where coherence properties are central to performance.",
    "The eight planets of the solar system in order from the Sun are Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune. Mercury is the smallest and closest to the Sun, with a year of 88 Earth-days. Venus is the second planet, hottest in the solar system due to its dense atmosphere. Earth is the third planet and the only one known to harbor life. Mars is the fourth planet, sometimes called the red planet for its iron-oxide surface. Jupiter is the fifth and the largest, a gas giant with a famous Great Red Spot storm. Saturn, the sixth, has the most prominent ring system. Uranus is the seventh, an ice giant tilted on its side. Neptune, the eighth and outermost, has the strongest winds in the solar system.",
    "An algorithm is a finite sequence of well-defined instructions used to solve a class of problems or to perform a computation. A function is a relation between sets that associates each input to exactly one output. A graph is a structure consisting of a set of vertices and a set of edges connecting them. A tree is a connected acyclic graph. A heap is a tree-based data structure satisfying the heap property. A hash table is a data structure mapping keys to values via a hash function. A queue is a collection in which elements are added at one end and removed at the other in first-in-first-out order. A stack is a last-in-first-out collection. A vector is an ordered list of numbers. A matrix is a rectangular array of numbers arranged in rows and columns.",
    "Once upon a time there was a kingdom. The kingdom had a king. The king had three sons. The three sons of the king were princes. The princes lived in a castle. The castle was in the kingdom. The kingdom was ruled by the king. The king ruled fairly. The princes were the future kings. The eldest prince was named Albert. The second prince was named Bernard. The youngest prince was named Charles. Albert was the future king of the kingdom. Bernard was the future duke of the western province. Charles was the future bishop of the cathedral. Albert married Beatrice, Bernard married Catherine, Charles married no one. Albert and Beatrice had two daughters: Diana and Eleanor.",
    "Antidisestablishmentarianism, pseudopseudohypoparathyroidism, floccinaucinihilipilification, supercalifragilisticexpialidocious, hippopotomonstrosesquippedaliophobia, pneumonoultramicroscopicsilicovolcanoconiosis. These are some of the longest words in English; their morphological structure tests how attention propagates information at the subword level. Each contains many distinct subword pieces; an attention head focused on subword recall will look distinctly different from one tracking sentence-level dependencies. The entropy of attention over context positions for these tokens is informative about the head's role: low-entropy heads concentrate on a small number of keys, while high-entropy heads spread weight across many positions in the context window.",
    "let pi = 3.14159265\nlet e = 2.71828182\nlet sqrt2 = 1.41421356\nlet golden = 1.61803399\nlet euler_mascheroni = 0.57721566\nlet apery = 1.20205690\nlet catalan = 0.91596559\n\nprint('pi =', pi)\nprint('e =', e)\nprint('sqrt2 =', sqrt2)\nprint('golden =', golden)\nprint('euler =', euler_mascheroni)\nprint('apery =', apery)\nprint('catalan =', catalan)\n\n// Recall: pi appears at line 1, e at line 2, sqrt2 at line 3, golden at line 4, euler at line 5, apery at line 6, catalan at line 7. The numerical value of pi to eight decimals is 3.14159265 and the numerical value of e is 2.71828182.",
    "The mitochondria are membrane-bound cellular organelles that produce most of the chemical energy needed to power the cell's biochemical reactions. Chemical energy produced by the mitochondria is stored in a small molecule called adenosine triphosphate, abbreviated ATP. Mitochondria contain their own genome that is separate from the nuclear genome of the cell. The mitochondrial genome is circular and inherited maternally in most mammals. Mitochondria are involved in apoptosis, calcium signaling, the synthesis of certain steroids, and the regulation of cellular metabolism. Mitochondrial dysfunction is associated with a wide range of diseases, including diabetes, neurodegenerative disorders, and various cancers. The number of mitochondria per cell varies by tissue type and energetic demand.",
    "The variable x is set to 5. The variable y is set to 10. The variable z is set to x plus y, which equals 15. We then compute w as z times 2, giving 30. Finally, q is w minus x, equal to 25. Now we introduce additional variables: u equals 7, v equals 14, t equals u plus v, which equals 21. Then s equals t times 3, equal to 63. Finally, r equals s minus u, equal to 56. Recall that x = 5, y = 10, z = 15, w = 30, q = 25, u = 7, v = 14, t = 21, s = 63, r = 56. The sum x plus y plus z plus w plus q plus u plus v plus t plus s plus r is 246.",
    "User: What is the capital of France? Assistant: The capital of France is Paris. User: And the capital of Italy? Assistant: The capital of Italy is Rome. User: And Spain? Assistant: The capital of Spain is Madrid. User: And Germany? Assistant: The capital of Germany is Berlin. User: And the United Kingdom? Assistant: The capital of the United Kingdom is London. User: And Portugal? Assistant: The capital of Portugal is Lisbon. User: And Greece? Assistant: The capital of Greece is Athens. User: And Sweden? Assistant: The capital of Sweden is Stockholm. User: And Norway? Assistant: The capital of Norway is Oslo. User: Thanks. Assistant: You're welcome, glad to help.",
]


def run_one_model(name: str, T: int, n_top: int, batch_prompts: int, device: str,
                  out_dir: str, max_prompts: int = 16, layer_stride: int = 1) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
    print(f"=== model {name} (T={T}, n_top={n_top}, max_prompts={max_prompts}) ===")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, name.replace('/', '_') + '.json')
    if os.path.exists(out_path):
        print(f"[skip] {out_path}")
        return out_path

    tokenizer = AutoTokenizer.from_pretrained(name)

    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32, attn_implementation='eager'
    ).to(device).eval()

    cfg = model.config
    if hasattr(cfg, 'num_hidden_layers'):
        n_layer = cfg.num_hidden_layers
    else:
        n_layer = cfg.n_layer
    if hasattr(cfg, 'num_attention_heads'):
        n_head = cfg.num_attention_heads
    else:
        n_head = cfg.n_head

    inputs = tokenizer(PROMPTS, return_tensors='pt', padding='max_length',
                       truncation=True, max_length=T)
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    min_T = max(64, T // 2)
    keep = attention_mask.sum(dim=1) >= min_T
    input_ids = input_ids[keep]
    attention_mask = attention_mask[keep]
    if input_ids.shape[0] > max_prompts:
        input_ids = input_ids[:max_prompts]
        attention_mask = attention_mask[:max_prompts]
    n_prompts = input_ids.shape[0]
    print(f"  using {n_prompts}/{len(PROMPTS)} prompts of length >= {min_T} (T={T})")

    records: list[dict] = []
    t0 = time.time()
    with torch.no_grad():
        for p_idx in range(0, n_prompts, batch_prompts):
            batch = input_ids[p_idx:p_idx + batch_prompts]
            mask = attention_mask[p_idx:p_idx + batch_prompts]
            out = model(input_ids=batch, attention_mask=mask, output_attentions=True)
            attns = out.attentions
            for layer in range(0, n_layer, layer_stride):
                A_layer = attns[layer].float().cpu().numpy()
                for b in range(A_layer.shape[0]):
                    eff_T = int(mask[b].sum().item())
                    for head in range(n_head):
                        A = A_layer[b, head, :eff_T, :eff_T]
                        s_top, coh = fast_spectrum_and_coherence(
                            A, n_top=n_top, k_coh=6, n_splits=16)
                        records.append(dict(
                            model=name,
                            layer=layer,
                            head=head,
                            prompt_idx=p_idx + b,
                            T=eff_T,
                            spectrum=[float(x) for x in s_top.tolist()],
                            sigma1=float(s_top[0]),
                            coherence_median=float(coh.get('median_principal_cos', float('nan'))),
                            coherence_min=float(coh.get('min_principal_cos', float('nan'))),
                            operator_overlap_max=float(coh.get('max_operator_overlap', float('nan'))),
                            operator_overlap_median=float(coh.get('median_operator_overlap', float('nan'))),
                        ))
            print(f"  prompts {p_idx}..{p_idx + batch.shape[0]}  walltime {time.time()-t0:.1f}s")
    with open(out_path, 'w') as f:
        json.dump({'records': records, 'n_layer': n_layer, 'n_head': n_head}, f)
    print(f"  -> {out_path}  ({len(records)} records)")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+',
                   default=['gpt2', 'EleutherAI/pythia-160m'])
    p.add_argument('--T', type=int, default=256)
    p.add_argument('--n_top', type=int, default=64)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--max-prompts', type=int, default=16)
    p.add_argument('--layer-stride', type=int, default=1,
                   help='Sample every k-th layer (1 = all layers, 4 = every 4th)')
    p.add_argument('--out_dir', default='results/e3_lm')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    for name in args.models:
        run_one_model(name, T=args.T, n_top=args.n_top, batch_prompts=args.batch,
                      device=args.device, out_dir=args.out_dir,
                      max_prompts=args.max_prompts,
                      layer_stride=args.layer_stride)


if __name__ == "__main__":
    main()
