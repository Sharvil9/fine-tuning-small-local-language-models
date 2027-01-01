# License scope and third-party material

LICENSE applies to original owner-authored code and documentation only.
It does not relicense models, datasets, derived dataset examples, dependencies
or external research. No model weights, adapters, optimizer states, downloaded
corpora or third-party libraries are included in this source snapshot.

- Google Gemma and FunctionGemma: separate model terms/use restrictions;
  https://ai.google.dev/gemma/terms and https://ai.google.dev/gemma/prohibited_use_policy.
  Obtain base assets through their original authorized sources. Local adapters
  remain owner-held and are not distributed here.
- Amazon Science MASSIVE 1.1: CC BY 4.0. Compact recorded utterances/annotations
  and converted JSON examples retain that license, not MIT. Conversion preserves
  source annotations and represents slots as verbatim named occurrences.
  https://huggingface.co/datasets/AmazonScience/massive
  https://creativecommons.org/licenses/by/4.0/
  Cite FitzGerald et al. (2022), MASSIVE, and Bastianelli et al. (2020), SLURP:
  https://github.com/alexa/massive#citation
- Spider 1.0: Tao Yu et al., EMNLP 2018. Dataset-derived compact evidence retains
  CC BY-SA 4.0, including question/SQL examples and derived representations;
  changes are project splitting, scoring annotations and publication-safe path
  redaction. Raw datasets/databases are excluded. Upstream evaluation code is
  Apache-2.0; no license to that code is replaced by this MIT grant.
  https://yale-lily.github.io/spider and https://github.com/taoyds/spider
  https://creativecommons.org/licenses/by-sa/4.0/
- MLX / MLX-LM: Apple Inc., MIT. External dependencies are installed separately
  and keep their original notices: https://github.com/ml-explore/mlx-lm/blob/main/LICENSE.

Original historical artifact hashes identify canonical local originals.
Sanitized publication derivatives are separately mapped in PUBLICATION.json.
No source publication constitutes redistribution permission for excluded assets.

TOPv2 private M22 research experiment: Xilun Chen et al.(2020), Low-Resource
Domain Adaptation for Compositional Task-Oriented Semantic Parsing; official
Meta research release and the pinned WillHeld/top_v2 mirror. Exact source license
text was not recovered by a bounded search. No dataset records or experimental
adapters/weights are distributed; no commercial/distribution permission is
asserted. MIT covers only original code, not dataset/model material.
https://ai.meta.com/blog/democratizing-conversational-ai-systems-through-new-data-sets-and-research/
https://arxiv.org/abs/2010.03546
