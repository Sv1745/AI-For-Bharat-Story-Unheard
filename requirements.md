# Requirements Document: Agentic AI Memory Governor

## Introduction

This document specifies requirements for the Agentic AI Memory Governor, a production-grade AWS-native AI system designed to optimize Cognitive Velocity—the speed at which learners master complex domains such as AI/ML or Computer Architecture. This is NOT a traditional spaced repetition system. It is an agentic AI system that proactively predicts memory decay and intervenes before performance drops, shifting from passive repetition to active cognitive acceleration.

The system uses Reinforcement Learning to optimize scheduling, primes prerequisite concepts before difficult topics, generates adaptive scenario-based questions, detects cognitive fatigue, and uses contextual bridges (analogies + examples) to optimize long-term retention dynamically.

Primary Metric: Cognitive Velocity (rate of mastery over time)

## Glossary

- **System**: The Agentic AI Memory Governor platform
- **Cognitive Governor**: The autonomous Bedrock Agent that evaluates user state and triggers interventions
- **User**: A learner using the system to master complex technical domains
- **Concept**: An atomic unit of knowledge stored as a node in Amazon Neptune (e.g., "cache coherence", "MESI protocol")
- **Knowledge Graph**: A directed graph in Amazon Neptune where nodes represent concepts and edges represent prerequisite dependencies
- **Memory State**: A computed state including stability, retrievability, recall latency, and cognitive load
- **Cognitive Velocity**: The rate of mastery over time (primary success metric)
- **Review Session**: A period during which the user answers adaptive questions about concepts
- **Recall Probability**: The predicted likelihood that a user will correctly recall a concept
- **Cognitive Load**: A measure of mental effort and fatigue during learning
- **Stability**: How long a memory persists before significant decay
- **Retrievability**: The current ease of recalling a memory
- **RL Scheduler**: Reinforcement Learning model in Amazon SageMaker that optimizes scheduling decisions
- **MDP**: Markov Decision Process used to model the scheduling engine
- **GraphRAG**: Graph-based Retrieval Augmented Generation using Amazon Bedrock Knowledge Bases
- **Contextual Bridge**: Analogies and real-world examples generated to improve encoding strength
- **Agentic Intervention**: Proactive action taken by the Cognitive Governor to optimize learning

## Requirements

### Requirement 1

**User Story:** As a learner, I want the Cognitive Governor to proactively predict memory decay and intervene before performance drops, so that I maintain optimal cognitive velocity without waiting for forgetting to occur.

#### Acceptance Criteria

1. WHEN the Cognitive Governor evaluates user state THEN the System SHALL use the Amazon SageMaker RL model to predict recall decay based on stability score, retrievability, recall latency, cognitive load, time since last review, and success/failure streak
2. WHEN the RL Scheduler computes the next action THEN the System SHALL model the decision as a Markov Decision Process with states including memory state, cognitive load, and temporal factors
3. WHEN the RL Scheduler selects an action THEN the System SHALL choose from: schedule next review interval, prime prerequisite, increase difficulty, reduce difficulty, trigger contextual bridge, or suggest break
4. WHEN a user completes a review THEN the System SHALL log performance to Amazon DynamoDB and update the RL reward signal in Amazon SageMaker
5. WHEN the RL model updates its policy THEN the System SHALL maximize long-term retention and minimize mastery time while penalizing fatigue spikes

### Requirement 2

**User Story:** As a learner studying interconnected subjects, I want the Cognitive Governor to understand concept dependencies in Amazon Neptune and proactively prime prerequisite concepts before difficult topics, so that I build strong foundational knowledge.

#### Acceptance Criteria

1. WHEN the system stores a concept THEN the System SHALL create a node in Amazon Neptune with directed edges to prerequisite concepts and dependent concepts with weighted relationships
2. WHEN the Cognitive Governor prepares a difficult concept for review THEN the System SHALL query Amazon Neptune for the prerequisite chain and evaluate mastery of each prerequisite
3. WHEN a prerequisite concept is weak THEN the System SHALL prime the prerequisite first before presenting the dependent concept
4. WHEN a user fails to recall a concept THEN the System SHALL schedule reviews for all prerequisite concepts in the Amazon Neptune graph
5. WHEN a user successfully recalls a concept THEN the System SHALL update memory states for dependent concepts in DynamoDB based on the edge weight strength from Neptune

### Requirement 3

**User Story:** As a learner, I want the Cognitive Governor to generate adaptive, scenario-based questions using Amazon Bedrock, so that I develop deep understanding rather than memorizing static facts.

#### Acceptance Criteria

1. WHEN generating a question THEN the System SHALL use Amazon Bedrock (Amazon Nova or Anthropic Claude) to create adaptive variations based on the concept definition and current difficulty level
2. WHEN a user consistently answers correctly THEN the System SHALL increase question difficulty by generating scenario-based, counter-example, or application-level questions via Bedrock
3. WHEN a user struggles with a concept THEN the System SHALL generate simpler definitional or recall-level questions via Bedrock
4. WHEN generating questions THEN the System SHALL create at least four difficulty levels: recall, comprehension, application, and analysis
5. WHEN the Cognitive Governor generates a question THEN the System SHALL use GraphRAG with Amazon Bedrock Knowledge Bases to retrieve linked concepts from Neptune and ensure contextual relevance

### Requirement 4

**User Story:** As a learner, I want to see visual representations of my memory strength and cognitive velocity across topics, so that I can identify weak areas and track mastery progress.

#### Acceptance Criteria

1. WHEN a user views the dashboard THEN the System SHALL display a memory strength heatmap with nodes from Amazon Neptune sized by memory strength and colored by review urgency
2. WHEN computing memory strength THEN the System SHALL calculate a score based on stability, retrievability, recall latency, and cognitive load from DynamoDB memory states
3. WHEN displaying the knowledge graph THEN the System SHALL visualize prerequisite relationships from Amazon Neptune with edge weights indicating dependency strength
4. WHEN a user selects a concept THEN the System SHALL display the historical memory state trend over time and projected mastery timeline
5. WHEN showing cognitive velocity metrics THEN the System SHALL display the rate of mastery over time, average recall probability growth, and stability score progression

### Requirement 5

**User Story:** As a learner, I want the Cognitive Governor to detect cognitive fatigue in real-time and automatically adjust session intensity, so that I maintain effective learning without burnout.

#### Acceptance Criteria

1. WHEN tracking user responses THEN the System SHALL monitor response time, error clustering, session duration, and consecutive failures on mastered concepts in real-time
2. WHEN response times exceed 2x baseline average THEN the System SHALL flag potential cognitive fatigue
3. WHEN cognitive fatigue is detected THEN the System SHALL trigger the RL Scheduler to select a "reduce difficulty" or "suggest break" action
4. WHEN error rates spike above 50% in the last 5 questions THEN the System SHALL pause the review session and suggest a break
5. WHEN a user starts a new session THEN the System SHALL reset cognitive load indicators in the DynamoDB memory state

### Requirement 6

**User Story:** As a learner, I want the Cognitive Governor to generate contextual bridges (analogies and real-world examples) using GraphRAG, so that I encode information more effectively through semantic connections.

#### Acceptance Criteria

1. WHEN a user struggles with a concept THEN the System SHALL trigger the Cognitive Governor to generate contextual bridges using Amazon Bedrock with GraphRAG
2. WHEN generating contextual bridges THEN the System SHALL query Amazon Neptune for linked concepts and use Amazon Bedrock Knowledge Bases to retrieve relevant context
3. WHEN creating explanations THEN the System SHALL ensure generated analogies and examples reference actual graph nodes from Neptune
4. WHEN storing contextual bridges THEN the System SHALL persist user-preferred explanation types in DynamoDB
5. WHEN a concept has multiple contextual bridge variants THEN the System SHALL rotate through them during reviews based on RL policy recommendations

### Requirement 7

**User Story:** As a learner, I want the system to track detailed performance metrics and RL policy evolution, so that I can understand my cognitive velocity and learning optimization patterns.

#### Acceptance Criteria

1. WHEN a user completes a review THEN the System SHALL log response time, correctness, confidence rating, timestamp, and cognitive load score to Amazon DynamoDB ReviewLog table
2. WHEN displaying performance analytics THEN the System SHALL show cognitive velocity trends, average recall probability over time, stability score growth, and reduced forgetting curve slope
3. WHEN analyzing RL policy evolution THEN the System SHALL display policy vector changes, reward signal trends, and episode count from DynamoDB RLPolicyState table
4. WHEN a user views statistics THEN the System SHALL display total concepts mastered, review streak, projected mastery dates, and shortened mastery timeline metrics
5. WHEN performance data is collected THEN the System SHALL use it to update the Amazon SageMaker RL model and refine the scheduling policy

### Requirement 8

**User Story:** As a learner, I want to import existing study materials and have the Cognitive Governor automatically extract concepts and build the knowledge graph, so that I can leverage my current notes within the agentic system.

#### Acceptance Criteria

1. WHEN a user uploads study material THEN the System SHALL store the file in Amazon S3 and trigger a processing workflow
2. WHEN extracting concepts THEN the System SHALL use Amazon Bedrock to parse text content and identify atomic knowledge units and their prerequisite relationships
3. WHEN importing concepts THEN the System SHALL automatically create nodes and weighted edges in Amazon Neptune based on semantic relationships
4. WHEN processing uploaded content THEN the System SHALL use Amazon Bedrock to generate initial questions for each extracted concept at multiple difficulty levels
5. WHEN import is complete THEN the System SHALL present the Neptune knowledge graph for user review and allow manual edge weight adjustments

### Requirement 9

**User Story:** As a learner, I want to customize RL scheduling parameters and cognitive velocity targets, so that I can adapt the agentic system to my personal learning style and time constraints.

#### Acceptance Criteria

1. WHEN a user accesses settings THEN the System SHALL allow configuration of target recall probability threshold, cognitive velocity goals, and RL exploration rate
2. WHEN a user modifies settings THEN the System SHALL allow adjustment of maximum daily review count and preferred session duration
3. WHEN a user configures preferences THEN the System SHALL allow selection of preferred question types, difficulty progression rates, and contextual bridge frequency
4. WHEN settings are changed THEN the System SHALL update the Amazon SageMaker RL model hyperparameters and recalculate all pending schedules in DynamoDB
5. WHEN a user sets study time preferences THEN the System SHALL constrain the RL Scheduler to only schedule reviews within preferred time windows

### Requirement 10

**User Story:** As a learner, I want the system to work offline with cached questions and sync with AWS services when connection is restored, so that I can study without internet connectivity.

#### Acceptance Criteria

1. WHEN the user is offline THEN the System SHALL allow completion of scheduled reviews using pre-generated questions cached in IndexedDB
2. WHEN offline reviews are completed THEN the System SHALL store responses locally in IndexedDB for later synchronization with Amazon DynamoDB
3. WHEN internet connectivity is restored THEN the System SHALL synchronize all offline review logs to DynamoDB and trigger RL model updates in Amazon SageMaker
4. WHEN generating questions offline THEN the System SHALL use pre-generated question variants cached during the last online session from Amazon Bedrock
5. WHEN the user is offline THEN the System SHALL display cached memory strength visualizations with a staleness indicator and disable real-time Cognitive Governor interventions
