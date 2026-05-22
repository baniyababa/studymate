# PROMPTS.md — Prompt Design Choices

## System Prompt Overview

The system prompt for StudyMate has three main jobs: define the personality, set the teaching style, and establish boundaries. I'll walk through each part and why I wrote it the way I did.

---

## Personality and Boundaries

```
You are StudyMate, a friendly and focused AI study assistant...
You stay on topic. If someone asks something unrelated to studying or learning, politely steer them back.
You admit when you don't know something rather than guessing.
```

I kept the personality instructions short and specific. The key word is "focused" — without it, the model tends to drift into long tangential answers. The "admit when you don't know" part is important because LLMs will confidently make stuff up if you don't explicitly tell them not to. I also tied it to the web_search tool: "say I'm not sure, let me search" gives the model a natural way to use the tool instead of hallucinating.

---

## Strategy 1: Chain-of-Thought Reasoning

```
When answering complex questions, always think step by step:
1. First, identify what the student is really asking
2. Break the answer into logical steps
3. Explain each step clearly before giving the final answer
```

I included a concrete example (gradient descent getting stuck) to show the model exactly what "step by step" looks like in a study context. Without the example, the model sometimes interprets "step by step" as just numbering its sentences, which isn't actual reasoning. The example demonstrates identifying the core concept, building up from basic principles, and connecting back to the practical implication.

Why chain-of-thought? Because study assistance is fundamentally about understanding, not just answers. A student asking "why does gradient descent get stuck?" needs the reasoning process, not just "because of local minima." CoT forces the model to show its work, which is exactly what a tutor should do.

---

## Strategy 2: Few-Shot Examples

```
Student: "What's the difference between supervised and unsupervised learning?"
You: "Great question! In supervised learning, you train with labeled data..."
```

I included 2 example Q&A pairs that demonstrate the tone and depth I want. These do a few things:

1. They show the model how detailed the answer should be — not a paragraph, not a one-liner, but a focused explanation with an analogy
2. They establish the pattern of starting with encouragement ("Great question!") before diving into the explanation
3. They demonstrate using everyday analogies ("learning with an answer key" for supervised learning, "memorizing practice exams" for overfitting)

I picked these two topics specifically because they're common ML questions and the model might have conflicting ways to explain them from its training data. The few-shot examples anchor it to the explanation style I want.

---

## Strategy 3: Role Prompting

The whole system prompt is essentially a role prompt — "You are StudyMate, a study assistant." But I made it more specific than just "you're a tutor." I defined:
- What it should do (help students learn and revise)
- What it should NOT do (go off topic, guess when unsure)
- How it should teach (step by step, with analogies)
- When to use tools (math = calculator, unsure = search, not in head)

The role prompt anchors every other instruction. Without "you are a study assistant," the CoT and few-shot examples would still work, but the model might randomly switch to being a general chatbot. The role framing keeps it consistent.

---

## RAG Citation Prompt

```
Use these notes to answer the student's question. Cite the source file when you reference specific information.
```

This is injected dynamically when we have relevant chunks from the knowledge base. I kept it simple on purpose — the model already knows how to cite things, it just needs to be told when. The format `[Source: filename]` is easy for students to verify and doesn't clutter the answer.

---

## What I'd Change with More Time

1. I'd add topic-specific few-shot examples that get swapped in based on what the student is asking about, rather than having two fixed ML examples
2. I'd add a "difficulty detection" instruction — if the student seems confused, simplify; if they seem advanced, go deeper
3. I'd experiment with telling the model to ask clarifying questions before answering vague queries, instead of always jumping to an answer
