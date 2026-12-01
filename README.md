# Communication-Efficient World Models for Connected Driving

CS 272 Final Project (Fall 2026), San Jose State University
Andrew Young, Venkat Anoop Karlapudi

## Overview
An autonomous vehicle crosses an unsignalized intersection where a building blocks its view of cross traffic. It is able to ask connected neighbors for info, however each request has a communication cost. We train a request policy that learns when to ask and which neighbor to ask, while a model-based driving agent plans its actions with a learned world model.

## Setup
This project uses [uv](https://docs.astral.sh/uv/). From the repo folder, run:
```
uv sync
```

## Repository Layout
| Folder | Contents |
| --- | --- |
| `environment/` | **Environment code**: intersection-v0 wrapper, blocked zone visibility, neighbor replies |
| `agent/` | **Agent code**: world model, random shooting MPC planner, request policy DQN |
| `models/` | **Trained models** |
| `data/` | **Raw data** from experiments |
| `scripts/` | Scripts for running experiments |

## Running Experiments
To be filled in.

## Results
To be filled in.