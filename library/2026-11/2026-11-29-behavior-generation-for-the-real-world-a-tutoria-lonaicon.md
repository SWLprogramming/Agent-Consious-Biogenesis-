---
title: 'Behavior Generation for the Real World: A Tutorial on AICON'
authors:
- Vito Mengers
- Adrian Pfisterer
- Patrick Lowin
- Pu Xu
- Oliver Brock
published: '2026-11-29'
source: arxiv
doi: ''
url: http://arxiv.org/abs/2611.39746v1
clusters:
- consciousness_perception
- evolution_agency_teleology
- philosophy_methodology
is_intersection: true
relevance_score: 88
---

# Behavior Generation for the Real World: A Tutorial on AICON

**Оценка релевантности:** 88/100 · **Пересечение кластеров**

**Кластеры:** consciousness_perception, evolution_agency_teleology, philosophy_methodology

**Источник:** [arxiv](http://arxiv.org/abs/2611.39746v1) (2026-11-29)

## Ключевой тезис
Фреймворк AICON объединяет восприятие и целенаправленное действие в единую систему градиентной оптимизации, служащую моделью человеческого поведения и активного инференса.

## Краткий синтез
Публикация представляет фреймворк AICON, который объединяет восприятие и действие через градиентный спуск в графах рекурсивных оценщиков, выступая в том числе моделью человеческого зрения и поведения. Работа напрямую соотносится с активным инференсом, эмерджентной саморегуляцией и агентностью сложных систем. Это дает мощный методологический и математический инструмент для междисциплинарного моделирования когнитивных и биологических процессов.

## Аннотация (оригинал)
AICON (Active InterCONnect) generates behavior by gradient descent through a graph of recursive estimators coupled by differentiable constraints, without searching over future trajectories or hand-specifying controllers and transitions. Across a series of papers, it has produced robust real-world robot systems, including sequential manipulation with emergent interactive perception and failure recovery, multi-goal pushing, and articulated-object perception, and it has served as a model of human vision and behavior. This paper is the first unified account of AICON, written as a tutorial for roboticists and other scientists. It also adds two technical results that go beyond the earlier papers. First, we give one formulation in which a single constraint serves both perception and action: for perception, its residual updates the connected beliefs; for action, differentiating that update yields a factor in the goal gradient. Second, we show that this formulation requires no designed gating or switching: we only write down regularities, and the factor a constraint contributes to the gradient scales with the belief that the regularity currently holds. As beliefs change, some gradient paths steepen and others flatten, and selecting the steepest path yields the emergent subgoal sequencing observed in prior work, which we work through on a cube-in-drawer example. The tutorial part organizes inference schemes for Gaussian, categorical, and particle beliefs into one overview, gives a step-by-step recipe for building an AICON graph for a new problem, outlines interfaces with reinforcement learning and learning from demonstration, relates AICON to planning, control, model predictive control, factor graphs, and active inference, and states its limitations. An open-source implementation is available at https://github.com/tu-rbo/aicon.
