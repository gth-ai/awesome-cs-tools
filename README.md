
![Awesome CS Tools](ezgif-2-f5236de7c3.jpg) 
# Awesome CS Tools [![Awesome](https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg)](https://github.com/gth-ai/awesome-cs-tools) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/gth-ai/awesome-cs-tools)

Welcome to the Awesome Computer Science Tools repository! This is a curated list of diverse tools and resources in computer science, covering areas such as Artificial Intelligence, Research, and Security. Each section includes open-source tools, free courses, and learning resources.
You can join our official [Telegram Chanel](https://t.me/awesomecstools) to stay up-to-date about any new tool added !

[![MseeP.ai Security Assessment Badge](https://mseep.net/pr/gth-ai-awesome-cs-tools-badge.png)](https://mseep.ai/app/gth-ai-awesome-cs-tools)

## Table of Contents

- [Artificial Intelligence](#artificial-intelligence)
- [Research](#research)
- [Security](#security)

## Artificial Intelligence

### Open Source Tools
- [open-llms](https://github.com/gth-ai/open-llms): These LLMs (Large Language Models) are all licensed for commercial use (e.g., Apache 2.0, MIT, OpenRAIL-M). Contributions welcome!
- [llama.cpp](https://github.com/ggerganov/llama.cpp): The main goal of `llama.cpp` is to enable LLM inference with minimal setup and state-of-the-art performance on a wide variety of hardware - locally and in the cloud.
- [xplique](https://github.com/deel-ai/xplique): 🦊 **Xplique** (pronounced *\ɛks.plik\*) is a Python toolkit dedicated to explainability. The goal of this library is to gather the state of the art of Explainable AI to help you understand your complex neural network models. Originally built for Tensorflow's model it also works for PyTorch models partially.
- [OpenMMLab](https://github.com/open-mmlab): OpenMMLab builds the most influential open-source computer vision algorithm system in the deep learning era.
- [Gemma.cpp Google](https://github.com/google/gemma.cpp): A lightweight, standalone C++ inference engine for the Gemma foundation models from Google.
- [Ax](https://github.com/ax-llm/ax): Build intelligent agents with ease, inspired by the power of "Agentic workflows" and the Stanford DSP paper. Seamlessly integrates with multiple LLMs and VectorDBs to build RAG pipelines or collaborative agents that can solve complex problems. Advanced features streaming validation, multi-modal DSP, etc.
- [claude-hud](https://github.com/jarrodwatts/claude-hud): Claude Code plugin showing real-time context usage, active tools, spawned agents, and todos in a heads-up display.
- [DeepSpeed](https://github.com/microsoft/DeepSpeed): DeepSpeed empowers ChatGPT-like model training with a single click, offering 15x speedup over SOTA RLHF systems with unprecedented cost reduction at all scales.
- [Dify](https://github.com/langgenius/dify): Production-ready open-source platform for developing LLM applications. Combines agentic AI workflows, RAG pipelines, agent capabilities, model management, and observability. Features visual workflow builder, supports 100+ LLMs, 50+ built-in tools, and LLMOps monitoring.
- [Gradio](https://www.gradio.app/): Gradio is the fastest way to demo your machine learning model with a friendly web interface so that anyone can use it, anywhere!
- [Dough](https://github.com/banodoco/Dough): Dough is a tool for crafting videos with AI. The goal is to give you enough control over video generations that you can make beautiful creations of anything you imagine that feel uniquely your own.
- [Mem0](https://github.com/mem0ai/mem0) : Mem0 provides a smart, self-improving memory layer for Large Language Models, enabling personalized AI experiences across applications.
- [RAG2F](https://github.com/rag2f/rag2f): Lightweight, plugin-first RAG framework. Swappable backends, isolated deps, composable pipelines.
- [FastHtml](https://www.fastht.ml/) : Built on solid web foundations, not the latest fads - with FastHTML you can get started on anything from simple dashboards to scalable web applications in minutes.
- [Local-File-Organizer](https://github.com/QiuYannnn/Local-File-Organizer) : An AI-powered file management tool that ensures privacy by organizing local texts, images, and PDFs.
- [AutoDAN-Turbo](https://github.com/SaFoLab-WISC/AutoDAN-Turbo): AutoDAN-Turbo: A Lifelong Agent for Strategy Self-Exploration to Jailbreak LLMs.
- [SMRY.ai](https://github.com/mrmps/SMRY): Revolutionizing article reading and paywall bypass with the power of AI. This tool generates summaries and gets past hard to avoid paywalls by using archive.org, googlebot, and (soon) archive.is, harnessing the advanced capabilities of OpenAI's ChatGPT API and the Vercel AI SDK.
- [VibeVoice](https://github.com/microsoft/VibeVoice): Open-source frontier voice AI by Microsoft — clone voices and transcribe 60-minute audio in a single pass.
- [chandra](https://github.com/datalab-to/chandra): OCR model for complex tables, forms, and handwriting — handles documents that break traditional OCR.

### Open Source Agent Tools
- [agent-qa](https://vostride.com): vostride's natural-language QA agent for web, Android and iOS apps, with memidex persistent memory, validated self-improvement, CLI/MCP workflows, and reviewable evidence. [Source](https://github.com/vostride/agent-qa) under FSL-1.1-ALv2; free CLI with separate model-provider costs.
- [deja-vu](https://github.com/vshulcz/deja-vu): Local memory layer that searches coding-agent session logs and exposes cross-session recall over MCP.
- [Gortex](https://github.com/zzet/gortex): Code-intelligence engine that indexes repositories into a graph and exposes focused context to AI agents via CLI, MCP server, and API.
- [Health Vietnam](https://github.com/healthvietnam/healthvietnam.com): Open 15-language evidence-based health reference directory (CC BY 4.0) with 5 installable `SKILL.md` clinical/nutrition agent skills, a zero-auth Streamable HTTP Remote MCP server (`https://healthvietnam.com/mcp`, 5 read-only tools covering 37 calculators), OpenAPI 3.1 REST endpoints, and 41 free browser-private clinical calculators.
- [LeanCTX](https://github.com/yvgude/lean-ctx): Local Rust context layer for AI agents that gates visible files, remembers useful context, audits changes, and cuts token load.
- [llmtrim](https://github.com/fkiene/llmtrim): Self-hosted Rust tool that compresses LLM prompts, tool outputs, and replies behind a local proxy, MCP server, CLI, or library, quality-gated to cut token load without losing answers.
- [open-slide](https://github.com/1weiho/open-slide): Agent-first slide framework to generate and iterate decks with AI workflows.
- [Understand-Anything](https://github.com/Lum1104/Understand-Anything): Turn any codebase into an interactive, queryable knowledge graph for AI agents. Works with Claude Code, Codex, Cursor, Copilot, Gemini CLI. 30.2K⭐, 539 commits.
- [cocoindex](https://github.com/cocoindex-io/cocoindex): Incremental engine for long-horizon agents with change data capture and real-time indexing, keeping agent context fresh across sessions (Apache-2.0, Python/Rust).
- [agentic-inbox](https://github.com/cloudflare/agentic-inbox): Cloudflare’s open-source framework for autonomous email workflows — triage, route, and execute actions from inbox signals with agentic logic.
- [graphify](https://github.com/safishamsi/graphify): Turn any codebase or document folder into a queryable knowledge graph for AI coding agents using tree-sitter, Leiden clustering, and GraphRAG.
- [goose](https://github.com/block/goose): Open-source, extensible AI agent that can plan and execute development tasks (edit files, run commands, test) with multiple LLM backends.
- [Mastra](https://github.com/mastra-ai/mastra): TypeScript framework to build production AI agents and workflows with memory, tools, and eval support.
- [PydanticAI](https://github.com/pydantic/pydantic-ai): Python agent framework focused on type-safe LLM apps with Pydantic models, tools, and structured outputs.
- [agents](https://github.com/ed-donner/agents): Repository and toolkit for Complete Agentic AI Engineering, covering agent architecture, orchestration patterns, and production deployment strategies.
- [OpenManus](https://github.com/mannaandpoem/OpenManus): is an open-source project aimed at replicating the capabilities of the Manus AI agent, a groundbreaking general-purpose AI developed by Monica. 
- [ANUS](https://github.com/nikmcfly/ANUS): is a powerful, flexible, and accessible open-source AI agent framework designed to revolutionize task automation. Built with modern AI technologies and best practices, Anus represents the next generation of AI agent frameworks, offering unparalleled capabilities and ease of use.
- [OWL](https://github.com/camel-ai/owl): OWL is a cutting-edge framework for multi-agent collaboration that pushes the boundaries of task automation, built on top of the CAMEL-AI Framework.
- [OpenClaw](https://github.com/openclaw/openclaw): Your own personal AI assistant. Any OS. Any Platform. The lobster way.
- [awesome-claude-code](https://github.com/hesreallyhim/awesome-claude-code): Curated list of skills, hooks, slash-commands, agent orchestrators, and plugins for Claude Code by Anthropic — 37K+ stars.
- [SmolAgents](https://github.com/huggingface/smolagents): Lightweight agent SDK by Hugging Face for building AI agents and workflows.
- [LangGraph](https://github.com/langchain-ai/langgraph): Framework for building stateful, multi-actor applications with LLMs, integrates MCP for tool plug-and-play.
- [Atomic Agents](https://github.com/BerriAI/atomicagents): Open-source library designed to simplify the creation of multi-agent systems.
- [Browser-Use](https://github.com/browser-use/browser): Web automation framework with multi-threaded browser searches (20 steps/min), now with Parallel AI integration.
- [nanobot](https://github.com/HKUDS/nanobot): Ultra-lightweight personal AI assistant optimized for minimal resource usage while maintaining core assistant functionality. MIT licensed.
- [PicoClaw](https://github.com/sipeed/picoclaw): Ultra-efficient AI assistant in Go designed for very low-resource hardware (<10MB RAM), with fast startup and cross-architecture portability.
- [GPT Researcher](https://github.com/assafelovic/gpt-researcher): Autonomous deep-research agent that plans, searches, and generates source-backed reports across multiple LLM providers.
- [MolmoWeb](https://github.com/allenai/molmoweb): Open visual web agent by Allen AI for automating browser tasks with vision-based navigation.
- [Dynamiq](https://github.com/dynamiq-ai/dynamiq): Orchestration framework for agentic AI and LLM applications with 27 LLM providers, RAG pipelines, and graph workflows.
- [Agency-Agents](https://github.com/msitarzewski/agency-agents): Complete AI agency framework where each agent has a personality, defined processes, and deliverables — from frontend wizards to reality checkers. #1 GitHub Trending two weeks running. 53K+ stars, MIT licensed.
- [MiroFish](https://github.com/666ghj/MiroFish): Swarm intelligence engine that predicts anything. Simple, universal, open source.
- [OpenCLI](https://github.com/jackwener/OpenCLI): Turn any website into a CLI command for your AI agent — uses your logged-in browser session under the hood. Apache-2.0.
- [Paperclip](https://github.com/paperclipai/paperclip): Open-source orchestration platform for building fully autonomous AI-agent companies. Node.js + React UI with org charts, budgets, governance, and agent coordination. "If OpenClaw is an employee, Paperclip is the company."
- [VisionClaw](https://github.com/sseanliu/VisionClaw): Real-time AI assistant for Meta Ray-Ban smart glasses. See what you see, hear what you say, and take actions on your behalf -- all through voice. Built on Meta Wearables SDK + Gemini Live API + OpenClaw.
- [Monty](https://github.com/pydantic/monty): Minimal, secure Python interpreter written in Rust for AI agents. Microsecond startup, strict sandboxing vs Docker's 195ms. Enables safe code execution without containers.
- [project-nomad](https://github.com/Crosstalk-Solutions/project-nomad): Offline survival computer packed with AI — runs local models anywhere with zero internet dependency.
- [OpenSandbox](https://github.com/alibaba/OpenSandbox): Alibaba's open-source secure sandbox runtime for AI agents — isolated Python/shell execution with resource limits, perfect for code-gen agent safety.
- [ClawWork](https://github.com/HKUDS/ClawWork): OpenClaw as your AI coworker — autonomous work agent framework that earned $10K in 7 hours. Integrates with OpenClaw for productive task execution.
- [CoPaw](https://github.com/agentscope-ai/CoPaw): Personal AI assistant workstation by Alibaba with multi-channel support (DingTalk, Feishu, QQ, Discord, Telegram), memory, cron scheduling, and extensible skills.
- [DeerFlow](https://github.com/bytedance/deer-flow): ByteDance's open-source SuperAgent harness for deep research and coding — orchestrates sub-agents, memory, sandboxes, tools, and skills to handle tasks from minutes to hours. Hit GitHub Trending #2.
- [AutoAgent](https://github.com/HKUDS/AutoAgent): Fully automated, zero-code LLM agent framework for building and orchestrating autonomous agent workflows.
- [AgentOps](https://github.com/AgentOps-AI/agentops): Observability and monitoring SDK for AI agents with tracing, cost tracking, and performance analytics.
- [Agno](https://github.com/agno-agi/agno): Open-source framework for building and operating multi-agent systems with memory, tools, and workflow orchestration at scale.
- [Awesome Agents](https://github.com/kyrolabs/awesome-agents): Curated list of open-source AI agent frameworks, tools, and production-ready projects across coding, automation, and research workflows.
- [NullClaw](https://github.com/nullclaw/nullclaw): Ultra-lightweight AI assistant infrastructure written in Zig (678KB binary, 1MB RAM, 2ms boot). Supports 22+ AI providers, 13 channels, 18+ tools.
- [MemPalace](https://github.com/MemPalace/mempalace): Best-benchmarked open-source AI agent memory system using chromadb with competitive recall across standard agent benchmarks. MCP-native. 52K+ stars in 6 weeks (MIT, Python).
- [openfang](https://github.com/RightNow-AI/openfang): Open-source Agent Operating System written in Rust. Provides execution, orchestration, and sandboxing for autonomous AI agents. MCP-native. 17.5K+ stars (Apache-2.0).
- [Composio](https://github.com/ComposioHQ/composio): Tool integration platform for AI agents with 1000+ toolkits, managed authentication, context management, and sandboxed workbench. Python & TypeScript SDKs.
- [Context Hub](https://github.com/andrewyng/context-hub): CLI by Andrew Ng that gives coding agents curated, versioned API docs with annotations and community feedback. Agents search, fetch, and learn from docs across sessions.
- [DeepAgents](https://github.com/langchain-ai/deepagents): Agent harness with planning tool, filesystem backend, and ability to spawn subagents. By LangChain.
- [everything-claude-code](https://github.com/affaan-m/everything-claude-code): Agent harness optimization toolkit — skills, memory, and security hardening for Claude Code, Codex, Cursor and beyond.
- [awesome-ai-anatomy](https://github.com/NeuZhou/awesome-ai-anatomy): Source code teardowns of 15 AI coding agents (Claude Code, Dify, OpenHands, Cline, Goose, Codex CLI + more). Architecture diagrams, design patterns, fact-checked.
- [last30days-skill](https://github.com/mvanhorn/last30days-skill): AI agent skill that researches any topic across Reddit, X, YouTube, HN, Polymarket, and the web — filtered to the last 30 days.
- [CrewAI](https://github.com/crewAIInc/crewAI): Multi-agent orchestration framework for building autonomous workflows with role-based agents and tool use.
- [VoltAgent](https://github.com/VoltAgent/voltagent): TypeScript AI agent engineering framework/platform with memory, RAG, guardrails, tools, MCP, and workflow support.
- [Goose](https://github.com/block/goose): Local, extensible open-source AI engineering agent that can execute code, edit files, run tools, and automate development workflows.
- [Letta](https://github.com/letta-ai/letta): Stateful agent platform (formerly MemGPT) focused on long-term memory and self-improving agent behavior.
- [autoresearch](https://github.com/karpathy/autoresearch): Autonomous AI research agent by Karpathy that runs ML experiments overnight, modifies training code, evaluates results, and iterates — all without human intervention.
- [AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw): Fully autonomous 23-stage research pipeline that turns a single research idea into a conference-ready paper. Chat an idea, get a paper. Integrates with OpenClaw.
- [CLI-Anything](https://github.com/HKUDS/CLI-Anything): Bridges the gap between AI agents and the world's software by making any CLI tool agent-native via auto-generated adapters.
- [Hermes-Agent](https://github.com/NousResearch/hermes-agent): Self-improving AI agent by Nous Research with a built-in learning loop: creates skills from experience, searches past conversations, and builds a persistent user model across sessions.
- [OpenViking](https://github.com/volcengine/OpenViking): Open-source context database for AI agents. Unifies memory, resources, and skills in a single layer.
- [page-agent](https://github.com/alibaba/page-agent): JavaScript in-page GUI agent by Alibaba. Control any web interface with plain language.
- [ClawTeam](https://github.com/HKUDS/ClawTeam): Agent swarm intelligence: one command triggers a full team of AI agents that delegate tasks, think together, and ship results. CLI-native, MIT licensed.
- [Qwen-Agent](https://github.com/QwenLM/Qwen-Agent): Alibaba's open-source agent framework built on Qwen LLMs, featuring tool use, planning, memory, and RAG — supports building autonomous multi-step agents.
- [Khoj](https://github.com/khoj-ai/khoj): Self-hostable AI second brain: answers from your docs or the web, custom agents, scheduled automations, and deep research with any local or cloud LLM.
- [open-swe](https://github.com/Upsonic/open-swe): Open-source autonomous coding agent that solves GitHub issues end-to-end — no cloud dependency.
- [ICM](https://github.com/rtk-ai/icm): MCP-native persistent memory engine for AI agents, delivered as a single binary with zero dependencies.
- [OpenBotX](https://github.com/openbotx/openbotx): Open-source platform for orchestrating AI agents from a web control panel. Multi-agent, real-time task board, skills marketplace, browser automation, scheduler — one command to start, no coding required.
- [GenericAgent](https://github.com/lsdefine/GenericAgent): Self-evolving meta-agent that grows its own native skill tree from a 3.3K-line seed, achieving full system control with 6x less token consumption through its unique reflective learning loop.
- [multica](https://github.com/multica-ai/multica): Open-source managed agents platform that turns coding agents into real teammates: assign tasks, track progress, compound skills across sessions, with a web dashboard and Docker self-hosting.
- [ESP-Claw](https://github.com/espressif/esp-claw): Chat Coding AI agent framework by Espressif (the ESP32 chip company), purpose-built for IoT and embedded devices. The first AI agent framework for microcontrollers and edge hardware.
- [Neuron AI](https://github.com/neuron-core/neuron-ai): PHP agentic framework for production AI apps with LLM integration, vector DBs, memory, full Laravel support, and multi-agent orchestration. MIT, 1.9K⭐.
- [oh-my-pi](https://github.com/can1357/oh-my-pi): AI coding agent for the terminal with hash-anchored deterministic edits, optimized tool harness, LSP, Python, browser, and subagents. Mature (v15.3.1, 5,935 commits, 617 tags). 7.3K⭐.
- [openhuman](https://github.com/tinyhumansai/openhuman): Personal AI superintelligence by Tiny Humans AI. Private, on-device, extremely active (2,180 commits, 24.6K⭐). Combines agent orchestration, tool use, and multi-provider support in a self-hostable package.

- [Orkas](https://github.com/Orkas-AI/Orkas): Open-source, local-first desktop AI workforce coordinated by a Commander through one chat.
- [Orbi](https://github.com/orbi-build/orbi): Open-source agent that takes a labeled GitHub issue to a reviewed, merged pull request and a tagged release; also runs ops tickets (AGPL-3.0, Python).

- [YYLO](https://github.com/yylo-dev/yylo): Terminal-native orchestrator for AI coding agents — Kanban, task worktrees, and typed merge flows across agent sessions.
- [A7s Builder](https://github.com/A7s-AI/a7s-builder): Wish-driven, agent-native full-stack AI product starter (MIT) on TanStack Start and Cloudflare Workers/D1/R2 using the official `cf` CLI (no Wrangler), with built-in Stripe/Dodo/Waffo billing, 8 locales, a `START.md` guide for coding agents (Codex, Claude Code, Orca, Antigravity), and optional A7s Analytics (A7s.ai) integration.

### Free Alternative App to ChatGPT:
- [Chat-SUTRA](https://chat.two.ai/): A low-cost language model designed to master over 30 languages, including underserved South Asian languages such as Gujarati, Marathi, Tamil and Telugu.
- [HuggingFaceChat](https://huggingface.co/chat/assistants): Free alternative to GPTs of ChatGPT.
- [Gemini](https://gemini.google.com/app): Google AI ChatBot.
- [Moshi](https://us.moshi.chat/?queue_id=talktomoshi): Moshi is an experimental conversational AI. Take everything it says with a grain of salt.
- [Nomic GPT4All](https://www.nomic.ai/gpt4all): Nomic's new LLM desktop app supports thousands of LLMs.
- [Ichigo](https://github.com/homebrewltd/ichigo):Local real-time voice AI (Formerly llama3-s). It's an open, ongoing research experiment to extend a text-based LLM to have native "listening" ability. Think of it as an open data, open weight, on device Siri.
- [Deepseek](https://chat.deepseek.com/): A chineese competitor of 01-preview of ChatGPT.
- [LeChat](https://chat.mistral.ai/chat): The recent updates to LeChat by MistralAI make it a solid alternative to ChatGPT Plus (Paid Version) thanks to the following features: Web Search with Citations, Canvas for Ideation, Online Editing, and Exportation.
- [Ai2](https://playground.allenai.org/): a fully open language model, outperforming Llama 3.1.
- [Qwen](https://chat.qwen.ai/): Alibaba AI ChatBot.

### Free Alternative App to Perplexity:
- [Perplexica](https://github.com/ItzCrazyKns/Perplexica): A open-source version of Perplexity : Perplexica is an open-source AI-powered searching tool or an AI-powered search engine that goes deep into the internet to find answers. Inspired by Perplexity AI, it's an open-source option that not just searches the web but understands your questions. It uses advanced machine learning algorithms like similarity searching and embeddings to refine results and provides clear answers with sources cited.
- [MindSearch](https://github.com/InternLM/MindSearch): MindSearch is an open-source AI Search Engine Framework with Perplexity.ai Pro performance. You can simply deploy it with your own perplexity.ai style search engine with either close-source LLMs (GPT, Claude) or open-source LLMs (InternLM2.5-7b-chat).

### Image Generation
- [FLUX](https://blackforestlabs.ai/#get-flux): offering state-of-the-art performance image generation with top of the line prompt following, visual quality, image detail and output diversity.

  
### Free Courses and Resources
- [ML-YouTube-Courses](https://github.com/dair-ai/ML-YouTube-Courses): A collection of Machine Learning courses available on YouTube.
- [Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide): Prompt Engineering Guide. Prompt engineering is a relatively new discipline for developing and optimizing prompts to efficiently use language models (LMs) for a wide variety of applications and research topics.
- [deep-learning-with-python-notebooks](https://github.com/fchollet/deep-learning-with-python-notebooks): Companion Jupyter notebooks for the book "Deep Learning with Python". This repository contains Jupyter notebooks implementing the code samples found in the book Deep Learning with Python, 2nd Edition (Manning Publications).
- [learn-claude-code](https://github.com/shareAI-lab/learn-claude-code): Educational repo that rebuilds Claude Code from scratch in Bash/TypeScript, teaching the core principles behind AI coding agents step by step.

#### For French 🇫🇷 Speakers 
- [Fondamental Deep Learning Courses](https://www.youtube.com/playlist?list=PLO_fdPEVlfKoanjvTJbIbd9V5d9Pzp8Rw): A serie of Fondamental Deep Learning courses on YouTube by Machine Learnia.
- [Deep learning course at New York University](https://lbourdois.github.io/cours-dl-nyu/): The course by Yann LE CUN (Godfather of DL) and Alfredo CANZIANI, translated into French by Loïck BOURDOIS

### Large (Language & Vision) Models
#### Tools
- [Arcee Trinity](https://github.com/arcee-ai/Trinity-Large-Thinking): Apache 2.0 open reasoning model designed for long-horizon agents and tool use. Built for complex, multi-step autonomous workflows.
- [Promptfoo](https://github.com/promptfoo/promptfoo): Test your prompts, agents, and RAGs. Red teaming, vulnerability scanning, and multi-model evaluation (GPT, Claude, Gemini, Llama). CLI + CI/CD integration. Used by OpenAI and Anthropic.
- [BAML (BoundaryML)](https://github.com/BoundaryML/baml): Domain-specific language and tooling for robust structured LLM output generation and prompt/version management.
- [LiteLLM](https://github.com/BerriAI/litellm): Unified LLM gateway/SDK to call 100+ model providers with OpenAI-compatible API, routing, and cost controls.
- [Quality Prompts](https://github.com/sarthakrastogi/quality-prompts): QualityPrompts implements 58 prompting techniques.
- [InternLM](https://github.com/InternLM/InternLM): tops open LLM leaderboard for models under 12B.
- [Awesome-LLM](https://github.com/Shubhamsaboo/awesome-llm-apps): A curated collection of awesome LLM apps built with RAG and AI agents. This repository features LLM apps that use models from OpenAI, Anthropic, Google, and even open-source models like LLaMA that you can run locally on your computer.
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory): A WebUI for Efficient Fine-Tuning of 100+ LLMs (ACL 2024).
- [Prompt engineering interactive tutorial](https://github.com/anthropics/courses/tree/master/prompt_engineering_interactive_tutorial): This course is intended to provide you with a comprehensive step-by-step understanding of how to engineer optimal prompts within Claude.
- [Opik](https://github.com/comet-ml/opik): Open-source end-to-end LLM Development Platform.
- [BitNet](https://github.com/microsoft/BitNet): Microsoft's official inference framework for 1-bit LLMs. Full performance, almost zero compute.
- [DSPy](https://github.com/stanfordnlp/dspy): LLM programming framework from Stanford for declarative prompting, optimization, and reliable pipelines.
  
#### RAG (Retrieval-Augmented Generation)
- [PixelRAG](https://github.com/StarTrail-org/PixelRAG): Pixel-native multimodal RAG for scalable web research using screenshots and VLMs instead of traditional text extraction.
- [Danswer](https://github.com/danswer-ai/danswer): Open-source enterprise AI assistant with connectors, access control, and production-ready RAG over internal knowledge bases.
- [Pathway](https://github.com/pathwaycom/pathway): Python framework for real-time data pipelines supporting LLM apps, streaming retrieval, and production RAG workflows.
- [Haystack](https://github.com/deepset-ai/haystack): End-to-end framework for LLM pipelines, RAG, agents, and retrieval orchestration.
- [LightRAG](https://github.com/HKUDS/LightRAG): Graph-based RAG that's simple, fast, and production-ready — accepted at EMNLP 2025. ~28K stars.
- [EdgeQuake](https://github.com/raphaelmansuy/edgequake): High-performance Rust GraphRAG framework for transforming documents into knowledge graphs for retrieval and generation.
- [M_Flow](https://github.com/FlowElement-ai/m_flow): Bio-inspired cognitive memory engine; a fundamentally new paradigm for Graph RAG with episodic + semantic memory.
- [Ragas](https://github.com/explodinggradients/ragas): Ragas is a framework that helps you evaluate your RAG pipelines.
- [RAGs](https://github.com/run-llama/rags): RAGs is a Streamlit app that lets you create a RAG pipeline from a data source using natural language.
- [RAGFlow](https://github.com/infiniflow/ragflow): RAGFlow is an open-source RAG engine based on deep document understanding.
- [GraphRAG](https://github.com/microsoft/graphrag): The GraphRAG project is a data pipeline and transformation suite that is designed to extract meaningful, structured data from unstructured text using the power of LLMs.
- [Awesome LLM Apps](https://github.com/Shubhamsaboo/awesome-llm-apps): A curated collection of awesome LLM apps built with RAG and AI agents. 
- [UltraRAG](https://github.com/OpenBMB/UltraRAG): Low-code framework for building advanced RAG pipelines and retrieval workflows.
- [RAG-Anything](https://github.com/HKUDS/RAG-Anything): All-in-one multimodal RAG framework for parsing and retrieving across complex document types.
- [GitNexus](https://github.com/abhigyanpatwari/GitNexus): Zero-server browser-based tool that transforms GitHub repos or ZIP files into interactive knowledge graphs with a built-in Graph RAG agent for code exploration.
- [Graphiti](https://github.com/getzep/graphiti): Real-time temporal knowledge graphs for AI agents — dynamic state tracking, history, and relationships updated continuously. 25.4K stars.
- [RAG-Lighter](https://github.com/stargazerwh/RAG-Lighter): Lightweight RAG framework with optimized retrieval and generation pipeline.
- [GibRAM](https://github.com/gibram-io/gibram): In-memory knowledge graph server designed for RAG / GraphRAG workflows. Written in Go.
- [WeKnora](https://github.com/Tencent/WeKnora): Go-based RAG/knowledge agent platform by Tencent with deep document understanding, multi-tenancy, and 32 releases. ~7.2K stars.
- [LEANN](https://github.com/yichuan-w/LEANN): [MLSys 2026] Learned embedding approximation compresses vector indexes to ~3% of original size — 97% storage savings while maintaining retrieval accuracy. Fully offline, privacy-first.
- [headroom](https://github.com/chopratejas/headroom): Context compression layer for AI agents that shrinks tool outputs, logs, files, and RAG chunks before they reach the LLM.
- [AtomicMemory](https://github.com/atomicstrata/atomicmemory): Portable semantic memory layer for AI agents with SDK, CLI, MCP server, framework adapters, and pgvector retrieval.

> This section was created as a tribute to my mentor, a RAG godfather.

### Research and Papers
- [PaperQA2](https://github.com/Future-House/paper-qa): Open-source scientific literature assistant for querying papers with grounded answers and citations.
- [ML-Papers-of-the-Week](https://github.com/dair-ai/ML-Papers-of-the-Week): A weekly list of top ML papers in your inbox.
- [Awesome Generative AI](https://github.com/aishwaryanr/awesome-generative-ai-guide): Generative AI is experiencing rapid growth, and this repository serves as a comprehensive hub for updates on generative AI research, interview materials, notebooks, and more!
- [SyntheX](https://github.com/arcadelab/SyntheX): This repository contains the training and testing scripts on the three SyntheX applications, namely hip imaging, surgical tool detection and covid. The associated data is provided in a separate folder. Detailed running instructions can be found in each sub folder.
- [awesome-object-detection](https://github.com/gth-ai/awesome-object-detection): This is a list of awesome articles about object detection.
- [Awesome Computer Vision](https://github.com/jbhuang0604/awesome-computer-vision): A curated list of awesome computer vision resources.
- [deeplearning-biology](https://github.com/hussius/deeplearning-biology): This is a list of implementations of deep learning methods to biology, originally published on Follow the Data. There is a slant towards genomics because that's the subfield that I follow most closely.
- [Awesome DeepBio](https://github.com/gokceneraslan/awesome-deepbio): A curated list of awesome deep learning applications in the field of computational biology.
  
#### Tools
- [Draft Detective](https://github.com/agencyenterprise/draft-detective): AI-powered academic peer-review assistant that checks citations, validates claims, flags unsupported assertions, and suggests relevant literature.
- [PaperSeek](https://github.com/MingfengHong/paperseek): Literature-search agent that rewrites queries, expands citation candidates, ranks papers, and exports reproducible evidence.
- [Open Paper](https://github.com/khoj-ai/openpaper): AI-assisted research workbench for managing papers, annotations, and literature reviews in one place.
- [PRISMA Literature Review Pipeline](https://github.com/CarinaSchoppe/PISMA-Literature-Review-Pipeline-Automation-Tool): Reproducible systematic-review pipeline with citation expansion, AI-assisted screening, PDF acquisition, CLI, and GUI.
- [ResearchClaw](https://github.com/ymx10086/ResearchClaw): Local-first research OS for papers, notes, experiments, chat bridges, skills, and MCP.
- [AI Research Skills](https://github.com/WenyuChiou/ai-research-skills): Cross-agent SKILL.md catalog for literature review, research design, writing, and delegation.
- [ResearchHarness](https://github.com/black-yt/ResearchHarness): Trusted-local harness for research agents with real tool use, end-to-end evaluation, and training-data collection.
- [Mercury MCP](https://github.com/norika1207-lab/mercury-mcp): Cross-architecture LLM internal-observation database exposed as MCP tools for agents.
- [MarkItDown](https://github.com/microsoft/markitdown): Converts diverse document formats (PDF, PPTX, DOCX, etc.) into clean Markdown for LLM and RAG pipelines.
- [Medecine](https://github.com/primakov/precision-medicine-toolbox): precision-medicine-toolbox is an open-source python package for medical imaging data preparation for data science tasks. This package is aimed to provide a tool to curate the imaging data and to perform exploratory feature analysis.
- [Dexter](https://github.com/virattt/dexter): Autonomous financial research agent with intelligent task planning, self-validation, and real-time market data access (income statements, balance sheets).
- [LangExtract](https://github.com/google/langextract): Google's Python library for extracting structured info from unstructured text using LLMs. Features source grounding, interactive visualization, parallel processing.
- [LanguageTool](https://github.com/languagetool-org/languagetool): An Open Source proofreading software for English, Spanish, French, German, Portuguese, Polish, Dutch, and more than 20 other languages. It finds many errors that a simple spell checker cannot detect.
- [timesfm](https://github.com/google-research/timesfm): Google's time-series foundation model — zero-shot forecasting without task-specific training.
- [Online LaTeX diff tool](https://3142.nl/latex-diff/): An online free tool is a wrapper script for latexdiff, which is the LaTeX alternative to Track Changes in Microsoft Word. By using this tool you avoid the command line and having to install Perl. We do not keep copies of your documents.
- [doi2bib](https://www.doi2bib.org/):Give us a DOI
- [Marker](https://github.com/VikParuchuri/marker): Converts PDF to markdown quickly and accurately.
- [Nexus](https://libstc.cc/#/):Help you to found any recent paper.
- [deep-researcher](https://github.com/jackswl/deep-researcher): Deep research agent built on Claude Code's agentic framework. Plans, searches, and generates citation-backed reports autonomously.
- [AI-Scientist](https://github.com/SakanaAI/AI-Scientist): The first comprehensive system for fully automatic scientific discovery, enabling Foundation Models such as Large Language Models (LLMs) to perform research independently.
- [MiroThinker](https://github.com/MiroMindAI/MiroThinker): Deep research agent scoring 74.0 on BrowseComp. Optimized for complex research + prediction tasks. Open weights.
- [AI-Scientist-v2](https://github.com/SakanaAI/AI-Scientist-v2): Automated scientific discovery via agentic tree search — generates hypotheses, runs experiments, and writes papers autonomously.
- [notebooklm-py](https://github.com/teng-lin/notebooklm-py): Unofficial Python API and agentic skill for Google NotebookLM. Full programmatic access via Python, CLI, and AI agents (Claude Code, Codex, OpenClaw).
- [PDF-Extract-Kit](https://github.com/opendatalab/PDF-Extract-Kit):PDF documents contain a wealth of knowledge, yet extracting high-quality content from PDFs is not an easy task.
- [GLM-OCR](https://github.com/zai-org/GLM-OCR): A 0.9B-parameter multimodal OCR model by Zhipu AI achieving state-of-the-art on OmniDocBench. Outputs semantic Markdown, JSON, LaTeX with 100+ language support.
- [MinerU](https://github.com/opendatalab/MinerU): Document parsing and structured extraction toolkit that converts complex PDFs and documents into LLM-ready outputs.
- [pgvectorscale](https://github.com/timescale/pgvectorscale): Postgres extension (Rust) by Timescale for high-throughput vector search using DiskANN indexing. Complements pgvector for production-scale RAG workloads. OSS licensed.
- [STORM](https://github.com/stanford-oval/storm): LLM-powered research assistant that plans, retrieves sources, and drafts grounded long-form reports.
- [DeepXiv SDK](https://github.com/DeepXiv/deepxiv_sdk): Research-agent SDK for paper discovery, progressive reading flows, and citation-aware synthesis over academic literature.
- [ml-intern](https://github.com/huggingface/ml-intern): 🤗 Open-source ML engineer that reads papers, trains models, and ships ML models autonomously.
- [Paper2Any](https://github.com/OpenDCAI/Paper2Any): Turn papers/text/topics into editable research figures, technical route diagrams, and presentation slides using multi-step agentic pipelines with LangGraph.
- [RD-Agent](https://github.com/microsoft/RD-Agent): Microsoft's open-source research and development agent that automates data-driven AI R&D workflows — data exploration, feature engineering, model training, and reporting.
- [Scientific Agent Skills](https://github.com/K-Dense-AI/scientific-agent-skills): 23 autonomous research agent skills covering literature review, experiment design, data analysis, and paper writing — plug-and-play for LLM-based research workflows. 19.5K stars.
- [Academic Research Skills](https://github.com/Imbad0202/academic-research-skills): Full academic pipeline for Claude Code — research → write → review → revise → finalize. 13.9K stars.
- [PaperDraw](https://github.com/xzx34/PaperDraw) - Lets Claude Code or Codex generate and compare candidate figures and tables for research papers.

#### Database
- [UC Irvine Machine Learning](https://archive.ics.uci.edu): Currently maintain 665 datasets as a service to the machine learning community.
- [paperswithcode](https://paperswithcode.com/datasets): Contains various Dataset with code and scientifs papers.
- [Kaggle Datasets](https://www.kaggle.com/datasets): Various datasets hosted by Kaggle.
- [HuggingFace🤗 Datasets](https://huggingface.co/datasets): Various datasets for Deep Learning and NLP hosted by Hugging Face.
- [re3data](https://www.re3data.org/): re3data is an online directory of research data repositories. This tool is designed to help researchers, research institutions and data managers find suitable repositories to store, share and preserve their research data.
- [Google Dataset Search](https://datasetsearch.research.google.com/): Google Dataset Search is an online tool developed by Google to help researchers and professionals find datasets available on the web.
- [Roboflow](https://universe.roboflow.com/): The world's largest collection of open source computer vision datasets and APIs.

#### HPC (High Performance Computing)
- [helpwiki sharcnet](https://helpwiki.sharcnet.ca/wiki/Online_Seminars) : Recordings of most of her webinars can be found on SHARCNET youtube channel. SHARCNET is the largest high performance computing consortium in Canada, involving 19 universities and colleges across southern, central and northern Ontario.

### ChatGPT Implementations
- [Awesome ChatGPT](https://github.com/stars/acheong08/lists/awesome-chatgpt): Awesome ChatGPT implementations.


## Dev
### Open Source Tools
- [Chrome MCP Server](https://github.com/hangwin/mcp-chrome): Chrome extension-based MCP server exposing browser automation, content analysis, and semantic search to AI assistants.
- [LangAlpha](https://github.com/ginlix-ai/langalpha): Claude Code for Finance — AI coding agent purpose-built for quantitative finance workflows, Wall Street use cases, and financial data analysis.
- [AionUi](https://github.com/iOfficeAI/AionUi): Free, open-source multi-AI agent desktop app — cross-platform cowork environment for Gemini CLI, Claude Code, Codex, Goose, and more with built-in file management and preview panels.
- [GitHub Agentic Workflows (gh-aw)](https://github.com/github/gh-aw): CLI toolkit for running agentic workflows integrated with GitHub development lifecycle.
- [NextReset](https://github.com/suringr/nextreset): Open-source Codex companion web resource for reset-history observations, official AI-service incident references, and a browser-local personal countdown.
- [OpenAI Skills Catalog (Codex Skills)](https://github.com/openai/skills): Reusable skills catalog for coding agents, with practical patterns for tool-enabled coding workflows.
- [Awesome Dev Tools](https://github.com/markodenic/web-development-resources): Awesome project about Web Development resources.
- [OpenDevin](https://github.com/OpenDevin/OpenDevin):A platform for autonomous software engineers, powered by AI and LLMs. OpenDevin agents collaborate with human developers to write code, fix bugs, and ship features.
- [Websim AI](https://websim.ai/): Create and discover worlds with WebSim, the browser for imagination.
- [Docling](https://github.com/DS4SD/docling): Docling parses documents and exports them to the desired format with ease and speed.
- [Awesome MCP Servers](https://github.com/appcypher/awesome-mcp-servers): A curated list of awesome Model Context Protocol (MCP) servers. MCP is an open protocol that enables AI models to securely interact with local and remote resources through standardized server implementations. This list focuses on production-ready and experimental MCP servers that extend AI capabilities through file access, database connections, API integrations, and other contextual services.
- [Crawl4ai](https://github.com/unclecode/crawl4ai): is the #1 trending GitHub repository, actively maintained by a vibrant community. It delivers blazing-fast, AI-ready web crawling tailored for LLMs, AI agents, and data pipelines. Open source, flexible, and built for real-time performance, Crawl4AI empowers developers with unmatched speed, precision, and deployment ease.
- [Google AI Edge Gallery](https://github.com/google-ai-edge/gallery): The Google AI Edge Gallery is an experimental app that puts the power of cutting-edge Generative AI models directly into your hands, running entirely on your Android (available now) and iOS (coming soon) devices. Dive into a world of creative and practical AI use cases, all running locally, without needing an internet connection once the model is loaded. Experiment with different models, chat, ask questions with images, explore prompts, and more!
- [Windmill](https://github.com/windmill-labs/windmill): Open-source developer platform that converts scripts into UIs, APIs, and cron jobs.
- [OpenHands](https://github.com/All-Hands-AI/OpenHands): Open-source software engineering agent for autonomous coding tasks on real repositories.
- [LiteLLM](https://github.com/BerriAI/litellm): Unified gateway/SDK to route across many LLM providers with fallback, budgets, and observability.
- [Aider](https://github.com/Aider-AI/aider): AI pair programming in your terminal. Edit code across entire repos with multi-model support, auto git commits, and works with dozens of languages.
- [Crush](https://github.com/charmbracelet/crush): Glamorous terminal-based AI coding agent by Charmbracelet. Multi-model, LSP-enhanced, session-based, MCP-extensible. Built on the Charm ecosystem (successor to OpenCode).
- [Plandex](https://github.com/plandex-ai/plandex): AI coding engine in your terminal for complex, multi-file tasks. Manages large changes in parallel with a review system before applying.
- [Kontext CLI](https://github.com/kontext-security/kontext-cli): Open-source CLI that gives AI coding agents scoped, short-lived credentials via OIDC and token exchange — no more hardcoded API keys in .env files.
- [awesome-openclaw-skills](https://github.com/VoltAgent/awesome-openclaw-skills): The awesome collection of OpenClaw Skills. Formerly known as Moltbot, originally Clawdbot.
- [E2B](https://github.com/e2b-dev/e2b): Open-source platform for agent orchestration and local data sovereignty.
- [claude-mem](https://github.com/thedotmack/claude-mem): A Claude Code plugin that automatically captures coding sessions, compresses them with AI, and injects relevant context into future sessions. Adds persistent memory to AI coding assistants.
- [Toprank](https://github.com/nowork-studio/toprank): Open-source MIT Claude Code plugin with 9 SEO and Google Ads skills. Connects Google Search Console, PageSpeed Insights, and the Google Ads API to ship fixes such as meta tag rewrites, JSON-LD schema generation, keyword bid adjustments, and CMS content pushes.
- [NotFair](https://github.com/nowork-studio/NotFair): Open-source Claude Code skills for SEO, GEO, Google Ads, and Meta Ads. Covers [site SEO analysis, keyword research, meta tags, schema markup, and content writing](https://github.com/nowork-studio/NotFair/tree/main/seo), [Google Ads audits, wasted-spend detection, and bid management](https://github.com/nowork-studio/NotFair/tree/main/google-ads), and [Meta Ads ROAS, creative fatigue, and audience overlap analysis](https://github.com/nowork-studio/NotFair/tree/main/meta-ads). Connects live data through the Google Ads MCP, Meta Ads MCP, Google Search Console MCP, and Google Analytics (GA4) MCP. MIT licensed, ~2.9k stars.
- [Superpowers](https://github.com/obra/superpowers): Agentic skills framework & software development methodology. Automatic planning, TDD, subagent workflows. Works with Claude Code, Codex, OpenCode.
- [Sweep](https://github.com/sweepai/sweep): AI coding assistant for development workflows, including issue-driven implementation and automated code changes.
- [OpenLIT](https://github.com/openlit/openlit): OpenTelemetry-native observability platform for LLM/agent applications, including tracing, evaluations, guardrails, and prompt tooling.
- [uv](https://github.com/astral-sh/uv): Extremely fast Python package and project manager written in Rust, suitable for reproducible dev environments and tooling workflows.
- [Awesome Self-Hosted](https://github.com/awesome-selfhosted/awesome-selfhosted): A curated list of free software network services and web applications you can host yourself — covering file sharing, communication, automation, media, and more. 2000+ tools indexed.
- [Firecrawl](https://github.com/mendableai/firecrawl): Turns any website into clean, LLM-ready structured data via crawling, scraping, and extraction — no config needed.
- [SkyPilot](https://github.com/skypilot-org/skypilot): Run, manage, and scale AI workloads on any infrastructure — Kubernetes, Slurm, 20+ clouds, or on-prem — via a single unified control plane.
- [lightpanda-browser](https://github.com/lightpanda-io/browser): Headless browser designed for AI and automation. No Chrome. No bloat. Written in Zig.
- [impeccable](https://github.com/pbakaus/impeccable): The design language that makes your AI harness better at design. Makes vibe-coded UI look intentional.
- [MoneyPrinterV2](https://github.com/FujiwaraChoki/MoneyPrinterV2): Automate making money online — AI-powered content and revenue generation pipeline.
- [MMORE](https://github.com/swiss-ai/mmore): Massive Multimodal Open RAG & Extraction. Scalable pipeline for processing, indexing, and querying multimodal documents (PDFs, videos, spreadsheets).
- [Serena](https://github.com/oraios/serena): Powerful MCP toolkit for coding that gives AI agents IDE-level semantic understanding of your codebase (22.7K⭐).
- [Archon](https://github.com/coleam00/Archon): First open-source harness builder for AI coding. Makes AI coding deterministic and repeatable (18.8K⭐, hit GitHub #1).
- [Sourcebot](https://github.com/sourcebot-dev/sourcebot): Self-hosted code search engine for humans and AI agents; semantic + regex search across repositories with built-in MCP integration.

### API
- [Public APIs](https://github.com/public-apis/public-apis): The Public APIs repository is manually curated by community members like you and folks working at APILayer. It includes an extensive list of public APIs from many domains that you can use for your own products.

## Security

### Open Source Tools
- [GitHub Security Lab Taskflow Agent](https://github.com/github/taskflow-agent): Open-source AI framework for security research workflows from GitHub Security Lab.
- [awesome-opensource-security](https://github.com/CaledoniaProject/awesome-opensource-security): A list of interesting open-source security tools, mostly reviewed and commented by me. The repo updates on a daily basis or whenever something interesting is out.
- [Snyk Open Source](https://github.com/snyk/snyk): AI agent for detecting and remediating open source vulnerabilities in codebases.
- [Shannon](https://github.com/KeygraphHQ/shannon): Fully autonomous AI pentester that finds actual exploits in web apps. Achieved 96.15% success rate on XBOW Benchmark. Tests for injection, XSS, SSRF, and broken authentication.

## For Computer Science Students
### Current Scholarship
#### Africa
#### Europe
#### America
Coming Soon
### Free Certifications
- [Anthropic Academy](https://www.anthropic.com/learn): Official learning hub by Anthropic — API development guides, enterprise deployment best practices, and resources for building with Claude (personal, work, and developer tracks).

## Contributing

We welcome contributions to this list! Please submit a pull request or open an issue to suggest additions or changes.

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details.
