
[![Apache 2.0][apache-shield]][apache] 
[![CC BY 4.0][cc-by-shield]][cc-by]
[![Code style][ruff-shield]][ruff]
[![Versioning][semver-shield]][semver]
[![Coverage Status][coveralls-shield]][coveralls]
[![Documentation Status][read-the-docs]][read-the-docs]

[apache]: https://opensource.org/licenses/Apache-2.0
[apache-shield]: https://img.shields.io/badge/License-Apache_2.0-blue.svg
[cc-by]: http://creativecommons.org/licenses/by/4.0/
[cc-by-shield]: https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg
[ruff]: https://github.com/astral-sh/ruff
[ruff-shield]: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json
[semver]: https://semver.org
[semver-shield]: https://img.shields.io/badge/semver-2.0.0-blue
[coveralls]: https://coveralls.io/github/petrobras/3W?branch=main
[coveralls-shield]: https://coveralls.io/repos/github/petrobras/3W/badge.svg?branch=main
[read-the-docs]: https://app.readthedocs.org/projects/threewtoolkit/badge/?version=latest

# Table of Content

* [Introduction](#introduction)
  * [Motivation](#motivation)
  * [Strategy](#strategy)
  * [Ambition](#ambition)
  * [Governance](#governance)
  * [Contributions](#contributions)
  * [AI Coding Agents](#ai-coding-agents)
  * [Licenses](#licenses)
  * [Versioning](#versioning)
  * [Questions](#questions)
* [3W Dataset](#3w-dataset)
  * [Structure](#structure)
  * [Overview](#overview)
* [3W Toolkit](#3w-toolkit)
  * [Structure](#structure-1)
  * [Incorporated Problems](#incorporated-problems)
  * [Examples of Use](#examples-of-use)
  * [Reproducibility](#reproducibility)
* [3W Community](#3w-community)

# Introduction

Testing!

This is the first repository published by Petrobras on GitHub. It supports the 3W Project, which aims to promote experimentation and development of Machine Learning-based approaches and algorithms for specific problems related to detection and classification of undesirable events that occur in offshore oil wells. 
				
The 3W Project is based on the 3W Dataset and on the 3W Toolkit, a software package that promotes experimentation with the 3W Dataset for specific problems. The name **3W** was chosen because this dataset is composed of instances from ***3*** different sources and which contain undesirable events that occur in oil ***W***ells.

## Motivation

Timely detection of undesirable events in oil wells can help prevent production losses, reduce maintenance costs, environmental accidents, and human casualties. Losses related to this type of events can reach 5% of production in certain scenarios, especially in areas such as Flow Assurance and Artificial Lifting Methods. In terms of maintenance, the cost of a maritime probe, required to perform various types of operations, can exceed US $500,000 per day.

Creating a dataset and making it public to be openly experienced can greatly foment the development of tools that can:

* Improve the process of identifying undesirable events in the drilling, completion and production phases of offshore wells;
* Increase the efficiency of monitoring the integrity of wells and subsea systems, whose related problems can generate invaluable losses for people, environment, and company's image.

## Strategy

The 3W is the first pilot of a Petrobras' program called [Conexões para Inovação - Módulo Open Lab](https://tecnologia.petrobras.com.br/modulo-open-lab). This pilot is an ***open project*** composed by two major resources:

* The [3W Dataset](#3w-dataset), which will be evolved and supplemented with more instances from time to time; 
* The [3W Toolkit](#3w-toolkit), which will also be evolved (in many ways) to cover an increasing number of undesirable events during its development.

Therefore, our strategy is to make these resources publicly available so that we can develop the 3W Project with a global community collaboratively.

## Ambition

With this project, Petrobras intends to develop (fix, improve, supplement, etc.):

* The [3W Dataset](#3w-dataset) itself;
* The [3W Toolkit](#3w-toolkit) itself;
* Approaches and algorithms that can be incorporated into systems dedicated to monitoring undesirable events in offshore oil wells during their respective drilling, completion and production phases;
* Tools that can be useful for our ambition.

## Governance

The 3W Project was conceived and publicly launched on May 30, 2022 as a strategic action by Petrobras, led by its department responsible for Flow Assurance and its research center ([CENPES](https://www.petrobras.com.br/inovacao-e-tecnologia/centro-de-pesquisa)). Since then, 3W has become increasingly consolidated at Petrobras in several aspects: more professionals specialized in labeling instances, more projects and teams using the resources made available by 3W, more investment in developing the digital tools needed to label and export instances, more interest in including different types of undesirable events that occur in wells during the drilling, completion and production phases, etc. 

Due to this evolution, from May 1st, 2024 the 3W's governance is now done with the participation of the Petrobras' department responsible for Well Integrity.

## Contributions

We expect to receive various types of contributions from individuals, research institutions, startups, companies and partner oil operators.

Before you can contribute to this project, you need to read and agree to the following documents:

* [CODE OF CONDUCT](CODE_OF_CONDUCT.md);
* [CONTRIBUTOR LICENSE AGREEMENT](CONTRIBUTOR_LICENSE_AGREEMENT.md);
* [CONTRIBUTING GUIDE](CONTRIBUTING.md).

It is also very important to know, participate and follow the discussions. See the discussions section.

## AI Coding Agents

This repository includes configuration files for AI coding agents, so that tools such as Claude Code, GitHub Copilot, Cursor, Gemini, Codex and others follow the project's conventions:

* [AGENTS.md](AGENTS.md) holds the instructions shared by all agents. Claude Code, GitHub Copilot, Cursor and Codex read it directly; [GEMINI.md](GEMINI.md) only points to it, since Gemini CLI looks for its own file name;
* [.agents/skills](.agents/skills) holds reusable task guides (`SKILL.md` files). The copy in `.claude/skills` is generated with `./bin/sync_agent_files` and must not be edited directly.

## Licenses

All the code of this project is licensed under the [Apache 2.0 License](https://opensource.org/licenses/Apache-2.0) and all 3W Dataset's data files (Parquet files saved in subdirectories of the [dataset](dataset) directory) are licensed under the [Creative Commons Attribution 4.0 International License](http://creativecommons.org/licenses/by/4.0/).

## Versioning

In the 3W Project, three types of versions will be managed as follows.

* Version of the 3W Toolkit: specified in the [pyproject.toml](pyproject.toml) file;
* Version of the 3W Dataset: specified in the [dataset.ini](dataset/dataset.ini) file;
* Version of the 3W Project: specified with tags in the git repository;
* We will exclusively use the semantic versioning defined in [https://semver.org](https://semver.org);
* Versions will always be updated manually;
* Versioning of the 3W Toolkit and 3W Dataset are completely independent of each other;
* The version of the 3W Project will be updated whenever, and only when, there is a new commit in the `main` branch of the repository, regardless of the updated resource: 3W Toolkit, 3W Dataset, 3W Project's documentation, example of use, etc;
* We will only use annotated tags and for each tag there will be a release in the remote repository (GitHub);
* Content for each release will be automatically generated with functionality provided by GitHub.

For detailed versioning rules, including SemVer guidelines for the 3W Toolkit, see [VERSIONING.md](VERSIONING.md).

## Questions

See the discussions section. If you don't get clarification, please open discussions to ask your questions so we can answer them.

# 3W Dataset

To the best of its authors' knowledge, this is the first realistic and public dataset with rare undesirable real events in oil wells that can be readily used as a benchmark dataset for development of machine learning techniques related to inherent difficulties of actual data. For more information about the theory behind each version of the 3W Dataset, please refer to publications listed in [CITATION.md](CITATION.md).

## Structure

The 3W Dataset consists of multiple Parquet files saved in subdirectories of the [dataset](dataset) directory and structured as detailed [here](3W_DATASET_STRUCTURE.md). 

## Overview

A 3W Dataset's general presentation with some quantities and statistics is available in [this](dataset/demos/_basic/main.ipynb) Jupyter Notebook.

# 3W Toolkit

The 3W Toolkit is a software package written in Python 3 that contains resources that make the following easier:

* [3W Dataset](#3w-dataset) overview generation;
* Experimentation and comparative analysis of Machine Learning-based approaches and algorithms for specific problems related to undesirable events that occur in offshore oil wells during their respective drilling, completion and production phases;
* Standardization of key points of the Machine Learning-based algorithm development pipeline.

> 📖 **Official Documentation**: For installation instructions, detailed API reference, and user guides, check out our [Read the Docs](https://threewtoolkit.readthedocs.io/en/latest/) page.

It is important to note that there are arbitrary choices in this toolkit, but they have been carefully made to allow adequate comparative analysis without compromising the ability to experiment with different approaches and algorithms.

For more information about the theory behind each version of the 3W Toolkit, please refer to publications listed in [CITATION.md](CITATION.md).

## Structure

The 3W Toolkit is implemented in sub-modules as discribed [here](3W_TOOLKIT_STRUCTURE.md).

## Incorporated Benchmarks

Benchmarks for specific tasks will be gradually incorporated into this project. They will be located in the `3W/benchmarks/` folder.

We encourage the community to contribute their own benchmarks. All specifications are detailed in the [Contributing Guide](CONTRIBUTING.md).

## Examples of Use

The list below with examples of how to use the 3W Toolkit will be incremented throughout its development.

* 3W Dataset's overviews:
  * [Baseline](dataset/demos/_basic/main.ipynb)
  * [André Machado's overview](dataset/demos/AndreMachado/main.ipynb)

For a contribution of yours to be listed here, follow the instructions detailed in the [CONTRIBUTING GUIDE](CONTRIBUTING.md).

## Reproducibility

For all results generated by the 3W Toolkit to be consistent, we recommend you create and use a virtual environment with the dependencies specified in the [pyproject.toml](pyproject.toml). Our recommended virtual environment manager is [uv](https://docs.astral.sh/uv/). Install `uv` according to the [official instructions](https://docs.astral.sh/uv/getting-started/installation/). Open a prompt on your operating system (Windows, Linux or MacOS). Make sure the current directory is the directory where you have the 3W. Run the following commands as needed:

* To create a virtual environment and install all dependencies:

**Linux / macOS (terminal):**
```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .
```

**Windows (cmd):**
```cmd
uv venv .venv
.venv\Scripts\activate.bat
uv pip install -e .
```

**Windows (PowerShell):**
```powershell
uv venv .venv
.venv\Scripts\Activate.ps1
uv pip install -e .
```

**Windows (Bash):**
```bash
uv venv .venv
source .venv/Scripts/activate
uv pip install -e .
```

* To use the 3W Toolkit resources interactively:
```
$ python
```
* To initialize a local Jupyter Notebook server:
```
$ jupyter notebook
```

# 3W Community

The 3W Community is gradually expanding and is made up of independent professionals and representatives of research institutions, startups, companies and oil operators from different countries.

More information about this community can be found [here](community/README.md).