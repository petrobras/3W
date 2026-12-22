---
# "required metadata section by JOSS"
title: "3W Toolkit: A Set of Tools for Oil & Gas Data Processing and Analysis"
tags:
  - Python
  - Jupyter notebooks
  - Signal processing
  - Time series
authors:
  - name: Ricardo E. V. Vargas
    affiliation: 1
    orcid: 0000-0001-6243-4590
  - name: Afrânio J. M. Junior
    affiliation: 1
    orcid: 0000-0002-7279-3981
  - name: Rafael Padilla
    corresponding: true
    affiliation: 2
    orcid: 0000-0001-5961-1613
  - name: Thadeu L. B. Dias
    affiliation: 2
    orcid: 0000-0003-3371-5291
  - name: Matheus E. Santo
    affiliation: 2
    orcid: 0009-0009-5672-815X
  - name: Eduardo H. Banaczewski
    affiliation: 2
    orcid: 0009-0007-1185-4115
  - name: Pedro H. B. Lisboa
    affiliation: 2
    orcid: 0000-0002-2931-4105
  - name: Gabriel H. B. Lisboa
    affiliation: 2
    orcid: 0009-0007-0525-8923
  - name: Luiza H. de A. Leite
    affiliation: 2
    orcid: 0009-0009-2426-7280
  - name: Matheus R. Parracho
    affiliation: 2
    orcid: 0009-0003-1578-889X
  - name: Bruno C. Martins
    affiliation: 2
    orcid: 0009-0006-8199-2006
affiliations:
  - index: 1
    name: Petrobras, Brazil
  - index: 2
    name: Universidade Federal do Rio de Janeiro (UFRJ), Brazil
reviewers:
  - github: mbsuraj
    name: Bhanu Suraj Malla
    orcid: 0009-0000-3593-2455    
bibliography: paper.bib
---

# Summary

The **3W Toolkit** is an open-source tool for time series processing, providing early undesirable event detection and diagnosis in oil well operations.

It has a modular architecture covering data preprocessing, feature extraction, time-series clustering, model training, performance evaluation, and graphical outputs. Designed primarily for analyzing operational time-series data from oil wells, the 3W Toolkit provides reusable components for preprocessing, modeling, and evaluating undesirable-event detection methods.. The **3W Toolkit** is available as a Python package with documentation and example workflows for integration with existing systems.

It targets early automatic detection and classification of failure events in oil and gas wells and pipelines, as depicted in \autoref{fig:toolkit}. The considered events belong to the public **3W Dataset** [@VazVargas2026;@vargas_2025], developed by Petrobras, a Brazilian oil holding company. The **3W Dataset** is the project reference dataset and is hosted on Figshare [@vargas_2025].

![3W Toolkit: Open-source tools for time series processing. \label{fig:toolkit}](assets/3Wtoolkit_overview.png)

# Statement of need

Prompt corrective actions help avoiding costly production-well interventions, making timely fault identification essential. Petrobras’s public **3W Dataset** documents fault types from oil-well operations. This pioneering dataset helped transform the oil and gas industry by providing the first public, realistic dataset containing real undesirable oil-well events.

The **3W Toolkit** is part of the **3W** project developed by [Petrobras](https://petrobras.com.br/), the [Signal, Multimedia and Telecommunications Laboratory (SMT)](https://www.smt.ufrj.br/), and [Signal Processing Laboratory (LPS)](https://www.pee.ufrj.br/lps-laboratorio-de-processamento-de-sinais/) at the Federal University of Rio de Janeiro (UFRJ). It provides tools to process and analyze large volumes of oil and gas exploration and production data, including well analysis and fault detection.

The **3W Toolkit** addresses the need for integrated, accessible tools for professionals handling large data volumes. Its modular framework supports multiple data preprocessing techniques, feature extraction methods, classifiers, and performance metrics. It provides a common comparison ground, avoiding incompatible experiments across researchers and companies. It also gives beginners in the [**3W Community**](https://github.com/petrobras/3W/blob/main/community/README.md) a ready-made package for exploring the **3W Dataset**.

Developed in Python, the toolkit integrates easily with Python-based systems and data analysis workflows. As open-source software, it also supports community collaboration and improvement.

The **3W Toolkit** has evolved across architecture, software design, data structures, and features. Among other improvements, the current version currently processes `.parquet` files for better memory efficiency and faster queries, streamlines large-scale workflows, and includes machine learning features for time-series anomaly detection and event classification. It now uses a modular, object-oriented package with dedicated sub-modules. Unlike the initial standalone scripts and Jupyter Notebooks for parsing raw sensor streams, the current release is a standardized package managed through modern dependency structures (pyproject.toml) and installed via PyPI.

# State of the field
Petrobras launched the **3W Community**, an international collaboration of researchers, startups, companies, and independent data scientists developing artificial intelligence and machine learning tools for early offshore oil-well event detection. With the widespread adoption of the [**3W Dataset**](https://github.com/petrobras/3W) among research institutions, the **3W Toolkit** was designed to streamline these efforts. 

While time-series toolkits (e.g., `sktime` [@sktime] , `tsfresh` [@tsfresh]) provide foundational algorithms, they lack domain-specific knowledge of oil-well variables, multi-source telemetry differences, and 3W operational constraints. Specifically, the **3W Toolkit** performs tasks that more general purpose packages cannot do: 

* **Multi-source ingestion:** Automatically fetches and validates the 3W Dataset, parses its taxonomy of `real`, `simulated`, and `drawn` instances.

* **Valve-aware cleaning:** Identifies and masks frozen or out-of-range continuous telemetry across events using interquartile (IQR) bounds, while explicitly preserving discrete valve-state variables (e.g., `ESTADO-DHSV`, `ESTADO-M1`) that legitimately remain constant over long periods—signals.

* **Transient-to-steady fault windowing:** Resolves label transitions between normal operation, transient stages and faults, applying causal start-padding (`pad_start`) so sliding-window evaluations remain synchronized across different window sizes.

Implementing these capabilities solely as `sktime` [@sktime] or `tsfresh` [@tsfresh] transformers was not pursued because standard `transform(X)` estimator APIs transform X independently of y and expect materialized in-memory arrays. But 3W stream variable-length events *lazily* from Parquet files via a shared `DatasetOutputs` container carrying signals, labels, and metadata together. Also, the preprocessing and windowing steps jointly transform signals and labels while fitting and splitting across event streams to prevent intra-event leakage.

Rather than competing with general-purpose tools, the **3W Toolkit** connects raw sensor data to established machine learning workflows, adopting widely accepted software engineering and data science practices. From a software engineering perspective, it provides a modular, configuration-driven architecture and consistent interfaces that integrate with the Python ecosystem, including scikit-learn, pandas, and NumPy. From a data science perspective, it supports validation strategies designed to mitigate data leakage across events and provides evaluation metrics suitable for imbalanced classification problems, such as F1-score, precision, and recall. Together, these practices promote reproducible experiments and consistent comparisons within the 3W Community. There are currently no other specialized Python packages, frameworks, or toolkits built specifically to address the heterogeneous composition and multi-source nature of the **3W Dataset**. Without a unified framework like the **3W Toolkit**, researchers must create isolated ingestion scripts, causing inconsistent handling of real, simulated, and hand-drawn synthetic instances. The **3W Toolkit** therefore consolidates one-off scripts into a reproducible platform.

# Software design 

Modularity is a cornerstone of the project. Each component operates independently and can be used, replaced, or updated without affecting others. This architecture improves flexibility and scalability, enabling customization and expansion. Reusable modules simplify maintenance because issues can be fixed locally. Modules can also be combined into tailored solutions, while new ones can be added without major restructuring.

The **3W Toolkit** modularity supports updates, while documentation improves accessibility. Its broad functionality encourages adoption by more users. The schema in \autoref{fig:UML} shows the toolkit’s main classes.

The architecture has two abstraction layers: *Core* and *Application*. The *Core* layer defines fundamental abstractions for dataset handling, preprocessing, feature extraction, modeling, training, and pipeline orchestration. These provide consistent interfaces that keep implementations interchangeable. Lightweight containers such as `DatasetOutputs` standardize communication between modules, reduce coupling, and improve result traceability.

The *Application* layer implements these abstractions through components for dataset loading, preprocessing, feature extraction, and modeling. Deep learning and traditional machine learning models are supported through PyTorch and scikit-learn, respectively. This separation supports heterogeneous modeling through one interface.

Rather than reimplementing existing machine learning algorithms or relying directly on framework-specific interfaces, the toolkit adopts its own abstractions to accommodate domain-specific time-series workflows and facilitate the integration of additional libraries beyond scikit-learn and PyTorch. This approach improves extensibility and promotes code reuse, at the cost of developing and maintaining additional abstraction and adaptation layers.


![Toolkit schema. \label{fig:UML}](assets/diagrama_classes_joss-background.drawio.svg)


Training uses specialized classes such as `TorchTrainer` and `SklearnTrainer`, both derived from `BaseTrainer`. Separating training logic from models enables reuse across models. Evaluation uses `ModelAssessment`, which produces standardized outputs independent of model type.

`Pipeline` orchestrates dataset loading, preprocessing, feature extraction, training, prediction, and assessment. Encapsulating these steps in one configurable component enables reproducible experiments and simplifies workflows such as cross-validation and performance evaluation.

The clustering module follows a different design approach. Originally introduced through an external contribution, its components retain scikit-learn's estimator conventions, allowing their composition through `sklearn.pipeline.Pipeline`, as demonstrated in Demo 06. This provides interoperability with the scikit-learn ecosystem and allows the use of existing community-developed functionality, at the cost of reduced interface consistency across the toolkit. Nevertheless, the clustering module shares the use of Pydantic-based configuration models with other components.

Pydantic was adopted to standardize configuration classes through typed fields, inheritance, default values, and runtime validation, reducing the need for manually implemented validation logic. For example, clustering configurations enforce numerical bounds and validate relationships between threshold parameters. This approach helps detect invalid configurations before workflow execution. The trade-off is an additional dependency and the need to comply with Pydantic's model declaration and validation conventions. Furthermore, supporting scientific data structures such as pandas DataFrames and Series requires allowing arbitrary types, whose internal consistency must be validated separately.

Finally, configuration-driven components and instantiation patterns make experiments easy to reproduce and modify. This design supports both research and production environments.


# Installation and usage

The **3W Toolkit** is currently distributed as part of the 3W Project repository. The source code can be obtained from the [3W repository](https://github.com/petrobras/3W), where the toolkit is located in the `toolkit/ThreeWToolkit` directory.
It is recommended to install it within an isolated Python environment. The latest stable release of the toolkit can be installed via `pip`. Its full documentation can be found in the [3W Toolkit documentation](https://threewtoolkit.readthedocs.io/en/latest/), which also includes [tutorial notebooks](https://threewtoolkit.readthedocs.io/en/latest/tutorials/index.html) demonstrating its usage.


# Features

The **3W Toolkit** provides a modular, extensible framework for time-series fault detection and classification in oil well operations. Its main capabilities include:

* **Dataset handling and filtering.**
Utilities load structured datasets (e.g., Parquet) and filter by event type, target classes, and custom file lists, enabling reproducible splits and controlled experiments.

* **Preprocessing pipelines.**
Reusable components provide signal cleaning, missing value imputation, normalization, label handling, and column transformations. They can be composed into sequential pipelines for consistent training and inference.

* **Feature extraction for time-series data.**
Window-based strategies include statistical descriptors, exponentially weighted statistics, and wavelet-based features, which can be combined into richer temporal representations.

* **Time-series clustering.**
Clustering (DTW-based) of different operational regimes, ranking of unusual well events, and assessment of consistency of well event structures.

* **Visualization and exploratory analysis.**
Built-in utilities inspect individual signals, compare series, and analyze correlations, helping users understand data before modeling.

* **Model training with heterogeneous backends.**
The framework supports deep learning (via PyTorch) and traditional machine learning (via Scikit-learn), providing a unified interface for training, prediction, and model persistence.

* **Pipeline-based workflow orchestration.**
An integrated abstraction defines end-to-end workflows covering loading, preprocessing, feature extraction, training, and evaluation, improving reproducibility and reducing boilerplate.

* **Evaluation and reporting.**
The toolkit provides standardized evaluation outputs, multiple metrics, and automated HTML and LaTeX reports for sharing and documentation.

* **Experiment reproducibility.**
Configuration-driven components and explicit dataset splitting, preprocessing, and model parameters enable consistent reproduction and comparison of experiments.


# Data Visualization

The 3W Toolkit provides a data visualization module (`DataVisualization`) for graphical temporal-series analysis, helping users explore, interpret, and communicate data patterns.

\autoref{fig:heat} shows a correlation heatmap generated by the **3W Toolkit**, while \autoref{fig:sensor} shows temporal signal plots. These visualizations support sensor comparison and analysis of relationships among measured variables.


![Correlation heatmap of sensor measurements. \label{fig:heat}](assets/correlation_heatmap.svg){width=85%}


![Temporal signals collected from multiple sensors. \label{fig:sensor}](assets/sensor_signal_1.svg){width=75%}


# Research impact statement
The **3W Toolkit** bridges industry and academia through collaboration between Petrobras and the Federal University of Rio de Janeiro (UFRJ). Researchers recently used **3W Toolkit** to standardize the 3W Dataset pipeline with automated cleaning, temporal alignment, and class selection for robust loading [@pessoa2026multivariate; @deandrade2026operadores]. Standardized selection, filtering, and loading routines ensure reproducibility and compliance with dataset-maintainer quality criteria. The toolkit provides an industry-validated sandbox, allowing academic contributions to be tested against real-world domain constraints, directly advancing the state of the art in well integrity and flow assurance automation.

Beyond the UFRJ development team, the toolkit is also used in community training through the **3W Workshop**, an open multi-institutional event organized by Petrobras and partner universities. At the **5th Workshop on the 3W Project**, researchers from the Federal University of Alagoas (UFAL) delivered the hands-on presentation *"Introduction to Machine Learning using the 3W Toolkit"*, using the package across data loading, preprocessing, feature extraction, modeling, clustering, and evaluation. Together, these publications, educational resources and workshop tutorials demonstrate both research utility and active multi-institutional adoption.

# Conclusions

The **3W Toolkit** is an open-source, modular framework for fault detection and classification in oil well operations. It flexibly integrates preprocessing, feature extraction, modeling, and evaluation for research and practical applications. Its unified pipeline and multiple modeling approaches support reproducible end-to-end machine learning workflows for time-series data. Jupyter notebooks provide step-by-step guidance for its features. 

Although primarily developed and evaluated using the **3W Dataset**, the **3W Toolkit** provides a modular machine learning framework with reusable components for time-series analysis. These include pipeline orchestration, model training, validation strategies designed to mitigate data leakage, windowing, missing-data handling, predictive models, and evaluation metrics suitable for imbalanced datasets.

However, domain-specific components, such as data loaders configured for the native structure of the 3W Dataset, sensor definitions, domain-specific preprocessing rules, and fault-class semantics, may require adaptation when working with other datasets.

The toolkit does not currently provide native support for exploration-specific data formats, such as seismic surveys or well logs. Nevertheless, its modular architecture provides a foundation for extending its capabilities to other time-series datasets through appropriate data-loading and domain-specific components.

Such adaptations have not yet been experimentally validated in this work.

# Acknowledgements

The authors gratefully acknowledge the financial and technical support provided by Petrobras under Cooperation Agreement No. 0050.0129045.24, as well as the contributions of the Signal, Multimedia, and Telecommunications Laboratory (SMT) and the Signal Processing Laboratory (LPS) at the Federal University of Rio de Janeiro (UFRJ).

Petrobras participated in the development of the 3W Toolkit in collaboration with researchers at UFRJ.

# AI usage disclosure
This project used Cursor 3.0, powered by Composer 2, to generate and add docstrings throughout the codebase. Claude Sonnet 4.6 was used to format text in the demo notebooks and generate prototypes not present in the codebase. All contributions were carefully reviewed by multiple authors for consistency and accuracy. All core design decisions were made by humans. No AI was used in writing this article.

# References
