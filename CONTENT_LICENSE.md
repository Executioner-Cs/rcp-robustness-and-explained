# Licensing and attribution

## Original work

The project’s original code is licensed under [Apache License 2.0](LICENSE). Its original prose, original illustrations and synthetic examples are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These grants cover the project’s original contributions.

## Sources

- **RCP method and paper.** Fabian David Schmidt, Donato Crisostomi, Carlos Lassance and Nils Reimers, *Rubric-Calibrated Preferences: Cross-Query Calibration of LLM Judgments via Item Response Theory*. The paper is CC BY-SA 4.0. The guide paraphrases the method and redraws the figures. [arXiv v1](https://arxiv.org/abs/2609.35739v1)
- **Upstream software.** Cohere’s RCP repository is Apache-2.0 and contains its own `NOTICE`. This project cites and installs upstream packages separately. [Pinned LICENSE](https://raw.githubusercontent.com/cohere-ai/rcp/7ca1241452bb8beb2a4b2658be7b656db3e94d64/LICENSE) · [Pinned NOTICE](https://raw.githubusercontent.com/cohere-ai/rcp/7ca1241452bb8beb2a4b2658be7b656db3e94d64/NOTICE)
- **RCP NanoBEIR data.** Cohere’s release-2 dataset card at `cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e` declares CC BY 4.0 and preserves separate source-dataset and model-provider terms. This guide uses the five published pairs of 2PL item parameters in a synthetic calibration example and reports derived numerical results and model names. The dataset release supplies the parameters, tournament scores and rubric answers used in the refit. [Pinned dataset card and attribution](https://huggingface.co/datasets/fabianschmidt-cohere/rcp-ndcg-nanobeir/raw/cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e/README.md) · [Pinned item parameters](https://huggingface.co/datasets/fabianschmidt-cohere/rcp-ndcg-nanobeir/blob/cb6c981c80a70b6a46f8b7ba3a60206a9fab5d8e/provenance/item_params.qwen35.json)
- **Benchmark sources.** NanoBEIR is distributed through MTEB and draws on BEIR. The calibration and uncertainty checks use only FiQA, FEVER and NFCorpus. The upstream table check spans the broader release, including aggregate checks related to the human study. See the dataset cards for source-specific terms. [MTEB](https://github.com/embeddings-benchmark/mteb) · [BEIR](https://github.com/beir-cellar/beir)

The release export contains no underlying query or document text, dataset tables, judge transcripts, human-study records, or raw experiment archives. The chart payload omits source query identifiers. The calibration regression code references a published query ID to locate a fixture. The plotted statistics are derived from benchmark inputs, and the ten criterion values are attributed to the dataset release above. Third-party terms continue to apply to the material they cover.

RCP Explained is an independent project. The guide and code were developed with AI assistance.
