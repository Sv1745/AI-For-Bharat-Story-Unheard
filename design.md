# Design Document: Agentic AI Memory Governor

## Overview

The Agentic AI Memory Governor is a production-grade AWS-native AI system designed to optimize Cognitive Velocity—the speed at which learners master complex domains such as AI/ML or Computer Architecture. This is NOT a traditional spaced repetition system. It is an agentic AI system that proactively predicts memory decay and intervenes before performance drops.

The system shifts from passive repetition to active cognitive acceleration by:
- Predicting recall decay using Reinforcement Learning
- Proactively priming prerequisite concepts before difficult topics
- Generating adaptive, scenario-based questions via Amazon Bedrock
- Detecting cognitive fatigue in real-time
- Using contextual bridges (analogies + examples) with GraphRAG
- Optimizing long-term retention dynamically

Primary Metric: Cognitive Velocity (rate of mastery over time)

The architecture is fully AWS-native, leveraging Amazon Bedrock for agentic AI, Amazon Neptune for knowledge graphs, Amazon SageMaker for Reinforcement Learning, and Amazon DynamoDB for state management.

## Architecture

### High-Level Architecture

```mermaid
graph TB
    subgraph Frontend
        A[Next.js UI] --> B[Dashboard]
        A --> C[Review Interface]
        A --> D[Knowledge Graph Visualizer]
        A --> E[Cognitive Velocity Analytics]
        A --> F[IndexedDB Offline Cache]
    end
    
    subgraph Backend
        G[FastAPI] --> H[AWS Lambda Functions]
        H --> I[Review Orchestrator]
        H --> J[Import Processor]
        H --> K[Sync Manager]
    end
    
    subgraph AI Layer
        L[Amazon Bedrock Agent Core] --> M[Cognitive Governor]
        N[Amazon Bedrock Knowledge Bases] --> O[GraphRAG Engine]
        P[Amazon Bedrock Models] --> Q[Amazon Nova / Claude]
    end
    
    subgraph ML Layer
        R[Amazon SageMaker] --> S[RL Scheduler Model]
        S --> T[MDP Policy Network]
    end
    
    subgraph Knowledge Graph
        U[Amazon Neptune] --> V[Concept Nodes]
        U --> W[Prerequisite Edges]
        U --> X[Weighted Relationships]
    end
    
    subgraph Data Layer
        Y[Amazon DynamoDB] --> Z[MemoryState Table]
        Y --> AA[ReviewLog Table]
        Y --> AB[RLPolicyState Table]
        AC[Amazon S3] --> AD[Study Materials]
        AC --> AE[Cached Questions]
    end
    
    A --> G
    G --> L
    G --> R
    G --> U
    G --> Y
    L --> N
    L --> P
    M --> S
    O --> U
```

### Technology Stack

**Frontend:**
- Next.js 14 with TypeScript
- TailwindCSS for styling
- D3.js for knowledge graph visualization
- Recharts for cognitive velocity analytics
- IndexedDB for offline storage

**Backend:**
- FastAPI (Python)
- AWS Lambda for serverless compute
- AWS API Gateway for REST endpoints

**AI/Agentic Layer:**
- Amazon Bedrock Agent Core (Cognitive Governor)
- Amazon Bedrock Knowledge Bases (GraphRAG)
- Amazon Bedrock Models (Amazon Nova / Anthropic Claude)

**Machine Learning:**
- Amazon SageMaker for Reinforcement Learning
- Custom MDP-based policy network
- Continuous policy optimization

**Knowledge Graph:**
- Amazon Neptune (graph database)
- Gremlin query language
- Weighted directed edges

**Data Storage:**
- Amazon DynamoDB (memory states, review logs, RL policy)
- Amazon S3 (study materials, cached questions)

**Security & Deployment:**
- AWS IAM for role-based access
- AWS KMS for encryption
- TLS 1.3 for data in transit
- AWS CloudWatch for monitoring

## Components and Interfaces

### 1. Cognitive Governor (Bedrock Agent)

The Cognitive Governor is an autonomous Amazon Bedrock Agent that continuously evaluates user state and triggers proactive interventions.

**Key Responsibilities:**
- Evaluate user memory state continuously
- Trigger agentic interventions (prime prerequisite, adjust difficulty, generate contextual bridges)
- Choose optimal scheduling actions via RL policy
- Generate adaptive content using Amazon Bedrock models
- Orchestrate GraphRAG queries to Amazon Neptune

**Bedrock Agent Configuration:**
```python
agent_config = {
    "agent_name": "CognitiveGovernor",
    "foundation_model": "anthropic.claude-3-sonnet-20240229-v1:0",
    "instruction": """You are an autonomous Cognitive Governor that optimizes learning velocity.
    
    Your responsibilities:
    1. Continuously evaluate user memory state
    2. Predict recall decay before it occurs
    3. Proactively prime prerequisite concepts
    4. Adjust question difficulty dynamically
    5. Generate contextual bridges when needed
    6. Detect cognitive fatigue and intervene
    
    Use the RL Scheduler to select optimal actions.
    Query the Knowledge Graph for prerequisite chains.
    Generate adaptive questions at appropriate difficulty levels.""",
    "action_groups": [
        {
            "name": "SchedulingActions",
            "actions": ["schedule_review", "prime_prerequisite", "adjust_difficulty"]
        },
        {
            "name": "ContentGeneration",
            "actions": ["generate_question", "create_contextual_bridge"]
        },
        {
            "name": "StateEvaluation",
            "actions": ["evaluate_memory_state", "detect_fatigue"]
        }
    ]
}
```

**API Endpoints:**
- `POST /api/agent/evaluate`: Trigger Cognitive Governor evaluation
- `POST /api/agent/intervene`: Execute agentic intervention
- `GET /api/agent/state`: Get current agent decision state

### 2. RL Scheduler (Amazon SageMaker)

The RL Scheduler models the scheduling engine as a Markov Decision Process (MDP) and optimizes for long-term retention.

**MDP Formulation:**

**State Space:**
- Stability score (float)
- Retrievability (float)
- Recall latency average (ms)
- Cognitive load score (float)
- Time since last review (hours)
- Success/failure streak (int)
- Prerequisite mastery level (float)

**Action Space:**
- Schedule next review interval (continuous: 0.5h - 168h)
- Prime prerequisite (discrete: concept_id)
- Increase difficulty (discrete: +1 level)
- Reduce difficulty (discrete: -1 level)
- Trigger contextual bridge (discrete: analogy/example)
- Suggest break (discrete: 5min/15min/30min)

**Reward Function:**
```python
def compute_reward(state, action, next_state):
    reward = 0.0
    
    # Successful recall
    if next_state.recall_success:
        reward += 10.0
    
    # Reduced recall latency
    latency_improvement = state.recall_latency - next_state.recall_latency
    reward += latency_improvement * 0.01
    
    # Increased stability
    stability_gain = next_state.stability - state.stability
    reward += stability_gain * 5.0
    
    # Reduced forgetting rate
    forgetting_reduction = state.forgetting_rate - next_state.forgetting_rate
    reward += forgetting_reduction * 3.0
    
    # Penalize fatigue spikes
    if next_state.cognitive_load > 0.8:
        reward -= 5.0
    
    # Penalize excessive review frequency
    if action.interval < 1.0:  # Less than 1 hour
        reward -= 2.0
    
    return reward
```

**SageMaker Training Configuration:**
```python
rl_estimator = RLEstimator(
    entry_point="train_rl_scheduler.py",
    role=sagemaker_role,
    instance_type="ml.p3.2xlarge",
    framework="tensorflow",
    hyperparameters={
        "algorithm": "PPO",  # Proximal Policy Optimization
        "learning_rate": 0.0003,
        "gamma": 0.99,  # Discount factor
        "epsilon": 0.2,  # PPO clip parameter
        "batch_size": 64,
        "epochs": 10
    }
)
```

**API Endpoints:**
- `POST /api/rl/predict`: Get optimal action from RL policy
- `POST /api/rl/update`: Update policy with new reward signal
- `GET /api/rl/policy-state`: Get current policy parameters

### 3. Knowledge Graph Engine (Amazon Neptune)

Manages the knowledge graph of concepts and their prerequisite relationships using Amazon Neptune.

**Graph Schema:**

**Vertex (Concept):**
```gremlin
g.addV('concept')
  .property('concept_id', uuid)
  .property('title', string)
  .property('definition', string)
  .property('domain', string)
  .property('difficulty_base', float)
  .property('created_at', datetime)
```

**Edge (Prerequisite):**
```gremlin
g.V(concept_a_id)
  .addE('prerequisite_of')
  .to(V(concept_b_id))
  .property('weight', float)  // 0.0 to 1.0
  .property('relationship_type', string)  // 'required', 'recommended', 'related'
```

**Graph Operations:**

```python
# Get prerequisite chain
def get_prerequisite_chain(concept_id):
    query = """
    g.V(concept_id)
      .repeat(in('prerequisite_of'))
      .until(__.not(in('prerequisite_of')))
      .path()
      .by(valueMap())
    """
    return neptune_client.execute(query)

# Find weak prerequisites
def find_weak_prerequisites(concept_id, user_id):
    query = """
    g.V(concept_id)
      .in('prerequisite_of')
      .as('prereq')
      .where(
        __.select('prereq')
          .has('memory_state_' + user_id + '_stability', lt(0.5))
      )
      .valueMap()
    """
    return neptune_client.execute(query)

# Get dependent concepts
def get_dependent_concepts(concept_id):
    query = """
    g.V(concept_id)
      .out('prerequisite_of')
      .valueMap()
    """
    return neptune_client.execute(query)
```

**API Endpoints:**
- `POST /api/graph/concept`: Create concept node
- `POST /api/graph/edge`: Create prerequisite edge
- `GET /api/graph/prerequisites/{concept_id}`: Get prerequisite chain
- `GET /api/graph/dependents/{concept_id}`: Get dependent concepts
- `POST /api/graph/query`: Execute custom Gremlin query

### 4. GraphRAG Engine (Amazon Bedrock Knowledge Bases)

Implements Graph-based Retrieval Augmented Generation for contextual content generation.

**Knowledge Base Configuration:**
```python
knowledge_base_config = {
    "name": "ConceptKnowledgeBase",
    "data_source": {
        "type": "NEPTUNE",
        "connection_string": neptune_endpoint,
        "graph_query_template": """
        g.V('{concept_id}')
          .bothE()
          .bothV()
          .path()
          .by(valueMap())
        """
    },
    "embedding_model": "amazon.titan-embed-text-v1",
    "chunking_strategy": {
        "type": "SEMANTIC",
        "max_tokens": 512
    }
}
```

**GraphRAG Query Flow:**
1. User struggles with concept X
2. Cognitive Governor triggers contextual bridge generation
3. GraphRAG queries Neptune for linked concepts
4. Bedrock Knowledge Base retrieves relevant context
5. Amazon Bedrock generates analogy referencing graph nodes
6. Contextual bridge presented to user

**API Endpoints:**
- `POST /api/graphrag/query`: Execute GraphRAG query
- `POST /api/graphrag/generate-bridge`: Generate contextual bridge
- `GET /api/graphrag/context/{concept_id}`: Get graph context for concept

### 5. Question Generator (Amazon Bedrock)

Generates adaptive, scenario-based questions using Amazon Bedrock models.

**Difficulty Levels:**
1. **Level 1 - Recall**: "Define [concept]"
2. **Level 2 - Comprehension**: "Explain how [concept] works"
3. **Level 3 - Application**: "Given scenario X, apply [concept]"
4. **Level 4 - Analysis**: "Debug this incorrect implementation of [concept]"

**Generation Prompt Template:**
```python
def generate_question_prompt(concept, difficulty_level, graph_context):
    return f"""Generate an adaptive question for the concept: {concept.title}

Definition: {concept.definition}

Difficulty Level: {difficulty_level}

Related Concepts from Knowledge Graph:
{graph_context}

Requirements:
- Create a {difficulty_level} question
- Reference related concepts when appropriate
- For application/analysis levels, create realistic scenarios
- Ensure the question tests deep understanding, not memorization

Generate the question:"""
```

**API Endpoints:**
- `POST /api/questions/generate`: Generate adaptive question
- `POST /api/questions/evaluate`: Evaluate user answer
- `GET /api/questions/cache/{concept_id}`: Get cached questions

### 6. Cognitive Load Detector

Monitors user state in real-time and detects cognitive fatigue.

**Fatigue Signals:**
```python
class FatigueDetector:
    def detect_fatigue(self, session_state):
        signals = []
        
        # Response time spike
        if session_state.current_response_time > 2 * session_state.baseline_avg:
            signals.append(("response_time_spike", 0.8))
        
        # Error rate spike
        recent_errors = session_state.last_5_attempts.count(False)
        if recent_errors >= 3:  # 60% error rate
            signals.append(("error_spike", 0.9))
        
        # Session duration threshold
        if session_state.duration_minutes > 45:
            signals.append(("long_session", 0.6))
        
        # Consecutive failures on mastered concepts
        if session_state.failures_on_mastered >= 2:
            signals.append(("mastered_concept_failure", 0.85))
        
        # Aggregate fatigue score
        if signals:
            fatigue_score = max(score for _, score in signals)
            return fatigue_score > 0.7, signals
        
        return False, []
```

**API Endpoints:**
- `POST /api/cognitive/monitor`: Update cognitive load state
- `GET /api/cognitive/status`: Get current cognitive load status
- `POST /api/cognitive/reset`: Reset cognitive load indicators

## Data Models

### MemoryState (DynamoDB)
```python
{
    "user_id": "uuid",  # Partition Key
    "concept_id": "uuid",  # Sort Key
    "stability": 0.75,  # How long memory persists
    "retrievability": 0.82,  # Current ease of recall
    "recall_latency_avg": 2500,  # Average response time in ms
    "cognitive_load_score": 0.35,  # Current cognitive load
    "last_reviewed_at": "2026-02-13T10:30:00Z",
    "review_count": 12,
    "success_streak": 5,
    "failure_streak": 0,
    "last_updated": "2026-02-13T10:30:00Z"
}
```

### ReviewLog (DynamoDB)
```python
{
    "log_id": "uuid",  # Partition Key
    "timestamp": "2026-02-13T10:30:00Z",  # Sort Key
    "user_id": "uuid",
    "concept_id": "uuid",
    "question_text": "string",
    "user_answer": "string",
    "correct": true,
    "confidence": 4,  # 1-5 scale
    "response_time_ms": 2300,
    "difficulty_level": 3,
    "cognitive_load_score": 0.42,
    "rl_action_taken": "schedule_review",
    "rl_reward": 8.5
}
```

### RLPolicyState (DynamoDB)
```python
{
    "user_id": "uuid",  # Partition Key
    "policy_version": "v1.2.3",  # Sort Key
    "policy_vector": [0.23, 0.45, ...],  # Serialized policy weights
    "reward_signal": 7.8,
    "episode_count": 1523,
    "last_updated": "2026-02-13T10:30:00Z",
    "hyperparameters": {
        "learning_rate": 0.0003,
        "gamma": 0.99,
        "epsilon": 0.15
    }
}
```

### Concept (Amazon Neptune Vertex)
```python
{
    "concept_id": "uuid",
    "title": "Cache Coherence",
    "definition": "The consistency of data stored in local caches...",
    "domain": "Computer Architecture",
    "difficulty_base": 0.7,
    "created_at": "2026-01-15T08:00:00Z"
}
```

### PrerequisiteEdge (Amazon Neptune Edge)
```python
{
    "edge_id": "uuid",
    "from": "concept_a_id",  # Prerequisite
    "to": "concept_b_id",  # Dependent
    "weight": 0.85,  # Importance of prerequisite
    "relationship_type": "required",  # required/recommended/related
    "created_at": "2026-01-15T08:00:00Z"
}
```


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: RL state completeness
*For any* RL Scheduler prediction, the state vector should incorporate all seven factors: stability score, retrievability, recall latency, cognitive load, time since last review, success/failure streak, and prerequisite mastery level.
**Validates: Requirements 1.1**

### Property 2: MDP action space coverage
*For any* RL Scheduler decision, the selected action should be one of the six valid actions: schedule review interval, prime prerequisite, increase difficulty, reduce difficulty, trigger contextual bridge, or suggest break.
**Validates: Requirements 1.2**

### Property 3: Reward signal correctness
*For any* review completion, the RL reward signal should increase for successful recalls, reduced latency, and increased stability, and decrease for fatigue spikes and excessive review frequency.
**Validates: Requirements 1.4**

### Property 4: Policy optimization convergence
*For any* sequence of RL policy updates, the long-term average reward should be non-decreasing over episodes.
**Validates: Requirements 1.5**

### Property 5: Neptune graph bidirectional integrity
*For any* concept with prerequisites in Amazon Neptune, querying the prerequisite concepts should return the original concept as a dependent via the inverse edge traversal.
**Validates: Requirements 2.1**

### Property 6: Prerequisite chain evaluation
*For any* difficult concept, before presenting it for review, the Cognitive Governor should query Amazon Neptune for the complete prerequisite chain and evaluate mastery of each prerequisite.
**Validates: Requirements 2.2**

### Property 7: Weak prerequisite priming
*For any* prerequisite concept with stability < 0.5, the Cognitive Governor should prime that prerequisite before presenting the dependent concept.
**Validates: Requirements 2.3**

### Property 8: Failure cascades to prerequisites
*For any* concept failure, all prerequisite concepts in the Neptune graph should be scheduled for review with reduced intervals.
**Validates: Requirements 2.4**

### Property 9: Edge weight propagation
*For any* successful concept recall, the memory states in DynamoDB for dependent concepts should be updated proportionally to the Neptune edge weight.
**Validates: Requirements 2.5**

### Property 10: Bedrock question generation
*For any* question generation request, the system should invoke Amazon Bedrock (Nova or Claude) with the concept definition and difficulty level.
**Validates: Requirements 3.1**

### Property 11: Adaptive difficulty progression
*For any* concept where a user answers correctly N consecutive times (N ≥ 3), the Cognitive Governor should trigger the RL Scheduler to select an "increase difficulty" action.
**Validates: Requirements 3.2**

### Property 12: Difficulty reduction on struggle
*For any* concept where a user answers incorrectly M times within the last N attempts (M/N > 0.5), the Cognitive Governor should trigger the RL Scheduler to select a "reduce difficulty" action.
**Validates: Requirements 3.3**

### Property 13: GraphRAG context retrieval
*For any* question generation request, the system should use Amazon Bedrock Knowledge Bases to retrieve linked concepts from Neptune via GraphRAG.
**Validates: Requirements 3.5**

### Property 14: Memory state factor completeness
*For any* memory state calculation in DynamoDB, the state should include all four factors: stability, retrievability, recall latency, and cognitive load.
**Validates: Requirements 4.2**

### Property 15: Neptune visualization mapping
*For any* concept in the knowledge graph visualization, the node size should be monotonically related to the stability score from DynamoDB, and color should be monotonically related to review urgency.
**Validates: Requirements 4.3**

### Property 16: Cognitive velocity calculation
*For any* user, the cognitive velocity metric should be calculated as the rate of change of mastered concepts over time.
**Validates: Requirements 4.5**

### Property 17: Real-time fatigue monitoring
*For any* user response, the system should update the cognitive load score in DynamoDB and check for fatigue signals.
**Validates: Requirements 5.1**

### Property 18: Response time spike detection
*For any* sequence of responses where the current response time exceeds 2x the baseline average, the Cognitive Load Detector should flag cognitive fatigue.
**Validates: Requirements 5.2**

### Property 19: Agentic fatigue intervention
*For any* fatigue detection, the Cognitive Governor should trigger the RL Scheduler to select either a "reduce difficulty" or "suggest break" action.
**Validates: Requirements 5.3**

### Property 20: Error spike break suggestion
*For any* session where error rate in the last 5 questions exceeds 50%, the system should pause the session and suggest a break.
**Validates: Requirements 5.4**

### Property 21: Session boundary reset
*For any* new session start, all cognitive load indicators in the DynamoDB memory state should be reset to initial values.
**Validates: Requirements 5.5**

### Property 22: GraphRAG contextual bridge generation
*For any* contextual bridge generation request, the system should query Amazon Neptune for linked concepts and use Amazon Bedrock Knowledge Bases to retrieve relevant context.
**Validates: Requirements 6.2**

### Property 23: Graph node reference in bridges
*For any* generated contextual bridge (analogy or example), the content should reference actual concept nodes from the Amazon Neptune graph.
**Validates: Requirements 6.3**

### Property 24: Contextual bridge persistence
*For any* user-preferred contextual bridge type, the preference should be persisted in DynamoDB and used for future generations.
**Validates: Requirements 6.4**

### Property 25: Bridge rotation policy
*For any* concept with multiple contextual bridge variants, the system should rotate through them based on RL policy recommendations.
**Validates: Requirements 6.5**

### Property 26: DynamoDB review log completeness
*For any* completed review, the ReviewLog entry in DynamoDB should contain all required fields: response time, correctness, confidence, timestamp, cognitive load score, RL action taken, and RL reward.
**Validates: Requirements 7.1**

### Property 27: Cognitive velocity trend calculation
*For any* user with performance data spanning multiple days, the system should calculate and display cognitive velocity trends showing the rate of mastery over time.
**Validates: Requirements 7.2**

### Property 28: RL policy state tracking
*For any* RL policy update, the RLPolicyState table in DynamoDB should be updated with the new policy vector, reward signal, and episode count.
**Validates: Requirements 7.3**

### Property 29: SageMaker model update trigger
*For any* new review log entry in DynamoDB, the system should trigger an update to the Amazon SageMaker RL model with the new reward signal.
**Validates: Requirements 7.5**

### Property 30: S3 study material storage
*For any* uploaded study material, the file should be stored in Amazon S3 and a processing workflow should be triggered.
**Validates: Requirements 8.1**

### Property 31: Bedrock concept extraction
*For any* study material processing, the system should use Amazon Bedrock to parse text content and identify atomic knowledge units and their relationships.
**Validates: Requirements 8.2**

### Property 32: Neptune graph construction
*For any* set of extracted concepts, the system should automatically create nodes and weighted edges in Amazon Neptune based on semantic relationships.
**Validates: Requirements 8.3**

### Property 33: Multi-level question generation
*For any* extracted concept, the system should use Amazon Bedrock to generate initial questions at multiple difficulty levels (recall, comprehension, application, analysis).
**Validates: Requirements 8.4**

### Property 34: RL hyperparameter update
*For any* user settings change, the system should update the Amazon SageMaker RL model hyperparameters and recalculate all pending schedules in DynamoDB.
**Validates: Requirements 9.4**

### Property 35: Time window constraint satisfaction
*For any* user with preferred study time windows, all RL Scheduler actions that schedule reviews should constrain the review times to fall within the preferred windows.
**Validates: Requirements 9.5**

### Property 36: IndexedDB offline caching
*For any* scheduled review with pre-generated questions, the questions should be cached in IndexedDB for offline access.
**Validates: Requirements 10.1**

### Property 37: Offline review local persistence
*For any* review completed offline, the review data should be stored in IndexedDB and marked for synchronization.
**Validates: Requirements 10.2**

### Property 38: DynamoDB sync round-trip
*For any* review data stored locally while offline, after synchronization, querying DynamoDB should return the same review data.
**Validates: Requirements 10.3**

### Property 39: Offline question cache usage
*For any* question generated while offline, the question should match one of the pre-cached question variants from Amazon Bedrock stored in IndexedDB.
**Validates: Requirements 10.4**

### Property 40: Cognitive Governor offline disable
*For any* offline session, real-time Cognitive Governor interventions should be disabled and a staleness indicator should be displayed.
**Validates: Requirements 10.5**


## Error Handling

### API Error Responses

All API endpoints follow consistent error response format:
```json
{
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable error message",
    "details": {},
    "request_id": "uuid"
  }
}
```

**Common Error Codes:**
- `CONCEPT_NOT_FOUND`: Requested concept does not exist in Amazon Neptune
- `INVALID_GRAPH`: Circular dependency detected in Neptune graph
- `RL_MODEL_ERROR`: Amazon SageMaker RL model prediction failed
- `BEDROCK_API_ERROR`: Amazon Bedrock service unavailable
- `NEPTUNE_CONNECTION_ERROR`: Cannot connect to Amazon Neptune
- `DYNAMODB_WRITE_ERROR`: Cannot write to DynamoDB table
- `INVALID_SCHEDULE`: RL Scheduler constraints cannot be satisfied
- `SYNC_CONFLICT`: Offline data conflicts with DynamoDB state

### Graceful Degradation

**Amazon Bedrock Unavailable:**
- Fall back to cached questions from Amazon S3
- Use template-based question generation
- Display notification to user about limited Cognitive Governor functionality
- Queue Bedrock requests for retry with exponential backoff

**Amazon SageMaker RL Model Failure:**
- Fall back to simple heuristic scheduling (exponential intervals)
- Log error to CloudWatch for model retraining trigger
- Continue with degraded scheduling until model recovers
- Alert operations team via SNS

**Amazon Neptune Connection Loss:**
- Use cached graph data from DynamoDB
- Queue graph operations in SQS for later processing
- Switch to read-only mode for graph visualization
- Retry connection with exponential backoff

**Amazon DynamoDB Throttling:**
- Implement exponential backoff with jitter
- Use DynamoDB auto-scaling to handle load spikes
- Cache frequently accessed memory states in application layer
- Queue writes to SQS if throttling persists

### Validation

**Neptune Graph Validation:**
- Detect cycles using Gremlin traversal queries
- Reject edge additions that would create cycles
- Validate edge weight values are in [0.0, 1.0]
- Ensure concept_id references exist before creating edges

**RL Scheduler Validation:**
- Ensure state vector contains all required features
- Validate action is within defined action space
- Check reward signal is finite and within expected range
- Verify policy vector dimensions match model architecture

**Input Validation:**
- Sanitize all user-provided text to prevent injection attacks
- Validate confidence ratings are in [1, 5]
- Ensure response times are positive integers
- Validate S3 file uploads (type, size limits, virus scanning)

## Testing Strategy

### Unit Testing

**Framework:** pytest for FastAPI backend, Jest for Next.js frontend

**Coverage Requirements:**
- Minimum 85% code coverage for core business logic
- 100% coverage for AWS service integrations
- 100% coverage for data models and API serializers

**Key Unit Test Areas:**
- Amazon Neptune graph operations (add edge, detect cycles, find paths)
- DynamoDB memory state calculations with various input combinations
- RL Scheduler action selection with edge cases
- Cognitive Load Detector with boundary conditions
- Amazon Bedrock API integration with mocked responses
- GraphRAG query construction and parsing

**AWS Service Mocking:**
```python
import boto3
from moto import mock_dynamodb, mock_s3, mock_sagemaker

@mock_dynamodb
def test_memory_state_update():
    # Create mock DynamoDB table
    dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
    table = dynamodb.create_table(
        TableName='MemoryState',
        KeySchema=[
            {'AttributeName': 'user_id', 'KeyType': 'HASH'},
            {'AttributeName': 'concept_id', 'KeyType': 'RANGE'}
        ],
        AttributeDefinitions=[
            {'AttributeName': 'user_id', 'AttributeType': 'S'},
            {'AttributeName': 'concept_id', 'AttributeType': 'S'}
        ]
    )
    
    # Test memory state update logic
    # ...
```

### Property-Based Testing

**Framework:** Hypothesis for Python backend

**Configuration:**
- Minimum 100 iterations per property test
- Use custom generators for AWS-specific types (Neptune nodes, DynamoDB items, RL states)

**Property Test Requirements:**
- Each correctness property from the design document MUST be implemented as a property-based test
- Each test MUST be tagged with: `# Feature: ai-spaced-repetition, Property {number}: {property_text}`
- Tests should use realistic data generators that respect AWS service constraints

**Custom Generators:**
```python
from hypothesis import given, strategies as st
from hypothesis.strategies import composite

@composite
def neptune_concept_strategy(draw):
    """Generate valid Neptune concept vertices"""
    return {
        'concept_id': str(uuid.uuid4()),
        'title': draw(st.text(min_size=1, max_size=100)),
        'definition': draw(st.text(min_size=10, max_size=500)),
        'domain': draw(st.sampled_from(['AI/ML', 'Computer Architecture', 'Algorithms'])),
        'difficulty_base': draw(st.floats(min_value=0.0, max_value=1.0))
    }

@composite
def dynamodb_memory_state_strategy(draw):
    """Generate valid DynamoDB MemoryState items"""
    return {
        'user_id': str(uuid.uuid4()),
        'concept_id': str(uuid.uuid4()),
        'stability': draw(st.floats(min_value=0.0, max_value=1.0)),
        'retrievability': draw(st.floats(min_value=0.0, max_value=1.0)),
        'recall_latency_avg': draw(st.integers(min_value=500, max_value=10000)),
        'cognitive_load_score': draw(st.floats(min_value=0.0, max_value=1.0))
    }

@composite
def rl_state_strategy(draw):
    """Generate valid RL state vectors"""
    return {
        'stability': draw(st.floats(min_value=0.0, max_value=1.0)),
        'retrievability': draw(st.floats(min_value=0.0, max_value=1.0)),
        'recall_latency': draw(st.integers(min_value=500, max_value=10000)),
        'cognitive_load': draw(st.floats(min_value=0.0, max_value=1.0)),
        'time_since_review': draw(st.floats(min_value=0.1, max_value=168.0)),
        'success_streak': draw(st.integers(min_value=0, max_value=20)),
        'failure_streak': draw(st.integers(min_value=0, max_value=10))
    }
```

### Integration Testing

**Test Scenarios:**
1. **End-to-end Agentic Flow:**
   - Cognitive Governor evaluates state → RL Scheduler selects action → Bedrock generates question → User responds → DynamoDB updated → SageMaker model updated

2. **GraphRAG Pipeline:**
   - Upload study material to S3 → Bedrock extracts concepts → Neptune graph created → Bedrock Knowledge Base indexed → GraphRAG query executed

3. **Offline Sync:**
   - Complete reviews offline (IndexedDB) → Reconnect → Sync to DynamoDB → Verify Neptune graph updates → Trigger SageMaker retraining

4. **Cognitive Fatigue Detection:**
   - Simulate fatigue signals → Cognitive Load Detector flags → Cognitive Governor intervenes → RL Scheduler adjusts difficulty

**AWS LocalStack for Integration Tests:**
```python
# Use LocalStack to simulate AWS services locally
import os
os.environ['AWS_ENDPOINT_URL'] = 'http://localhost:4566'

def test_full_review_flow():
    # Test complete flow with LocalStack
    # DynamoDB, S3, SageMaker endpoints mocked
    pass
```

### Performance Testing

**Load Testing:**
- Simulate 1000 concurrent users reviewing concepts
- Measure AWS Lambda cold start times (target: < 1s)
- Measure API Gateway response times (target: p95 < 200ms)
- Test Amazon Bedrock API latency (target: < 2s per generation)
- Test Amazon SageMaker RL inference latency (target: < 50ms)

**AWS Service Performance:**
- Amazon Neptune query performance with 100k+ nodes (target: < 100ms)
- DynamoDB read/write throughput testing (target: 1000 RPS)
- S3 upload/download performance for study materials
- Bedrock Knowledge Base retrieval latency

**Scalability Testing:**
- Test DynamoDB auto-scaling under load
- Test Lambda concurrency limits and throttling
- Test Neptune cluster read replica performance
- Test SageMaker endpoint auto-scaling

### End-to-End Testing

**Framework:** Playwright for frontend E2E tests

**Critical User Flows:**
1. User registration → concept import (S3) → Neptune graph visualization → first review session
2. Complete 10 reviews → DynamoDB logs → cognitive velocity dashboard → adjust RL parameters
3. Review until fatigue detected → Cognitive Governor intervenes → break suggested → resume session
4. Go offline → complete reviews (IndexedDB) → reconnect → DynamoDB sync → verify Neptune updates

## Deployment Architecture

### AWS Infrastructure

**Frontend Deployment:**
- AWS Amplify for Next.js hosting
- Amazon CloudFront CDN for static assets
- AWS Lambda@Edge for API routes

**Backend Deployment:**
- AWS Lambda functions (FastAPI via Mangum adapter)
- Amazon API Gateway for REST endpoints
- AWS Lambda layers for shared dependencies

**AI/Agentic Layer:**
- Amazon Bedrock Agent Core (managed service)
- Amazon Bedrock Knowledge Bases (managed service)
- Amazon Bedrock Models (pay-per-use)

**ML Layer:**
- Amazon SageMaker endpoint for RL model inference
- Amazon SageMaker training jobs for policy updates
- Amazon SageMaker Model Registry for versioning

**Knowledge Graph:**
- Amazon Neptune cluster (primary + read replicas)
- Neptune Streams for change data capture
- Neptune ML for graph embeddings (optional)

**Data Storage:**
- Amazon DynamoDB tables (on-demand or provisioned capacity)
- Amazon S3 buckets (study materials, cached questions)
- Amazon S3 Intelligent-Tiering for cost optimization

**Infrastructure as Code:**
```yaml
# AWS CDK or CloudFormation
Resources:
  MemoryStateTable:
    Type: AWS::DynamoDB::Table
    Properties:
      TableName: MemoryState
      BillingMode: PAY_PER_REQUEST
      AttributeDefinitions:
        - AttributeName: user_id
          AttributeType: S
        - AttributeName: concept_id
          AttributeType: S
      KeySchema:
        - AttributeName: user_id
          KeyType: HASH
        - AttributeName: concept_id
          KeyType: RANGE
      StreamSpecification:
        StreamViewType: NEW_AND_OLD_IMAGES
  
  NeptuneCluster:
    Type: AWS::Neptune::DBCluster
    Properties:
      DBClusterIdentifier: concept-graph-cluster
      EngineVersion: 1.2.1.0
      StorageEncrypted: true
      
  SageMakerEndpoint:
    Type: AWS::SageMaker::Endpoint
    Properties:
      EndpointName: rl-scheduler-endpoint
      EndpointConfigName: !Ref SageMakerEndpointConfig
```

### Monitoring and Observability

**Metrics (Amazon CloudWatch):**
- API Gateway request count, latency, 4xx/5xx errors
- Lambda function duration, errors, concurrent executions
- DynamoDB consumed read/write capacity, throttled requests
- Neptune CPU utilization, Gremlin request rate
- SageMaker endpoint invocations, model latency
- Bedrock API call count, latency, throttling

**Custom Metrics:**
- Cognitive velocity per user
- RL policy reward signal trends
- Average recall probability over time
- Cognitive fatigue detection rate
- GraphRAG query success rate

**Logging (Amazon CloudWatch Logs):**
- Structured JSON logging with correlation IDs
- Lambda function logs with X-Ray tracing
- API Gateway access logs
- Neptune audit logs
- Bedrock API request/response logs

**Tracing (AWS X-Ray):**
- End-to-end request tracing across services
- Lambda function performance analysis
- DynamoDB query performance
- Bedrock API call tracing

**Alerts (Amazon CloudWatch Alarms + SNS):**
- API Gateway error rate > 5%
- Lambda function error rate > 2%
- DynamoDB throttling events
- Neptune CPU > 80%
- SageMaker endpoint latency > 100ms
- Bedrock API throttling or errors

**Dashboards (Amazon CloudWatch Dashboards):**
- Real-time system health overview
- User engagement metrics
- AWS service performance metrics
- Cost optimization metrics

## Security Considerations

### Authentication and Authorization

**AWS Cognito:**
- User authentication with Cognito User Pools
- JWT token-based API authorization
- Multi-factor authentication (MFA) support
- Social identity providers (Google, Facebook)

**IAM Roles and Policies:**
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "dynamodb:GetItem",
        "dynamodb:PutItem",
        "dynamodb:UpdateItem",
        "dynamodb:Query"
      ],
      "Resource": "arn:aws:dynamodb:*:*:table/MemoryState",
      "Condition": {
        "ForAllValues:StringEquals": {
          "dynamodb:LeadingKeys": ["${cognito-identity.amazonaws.com:sub}"]
        }
      }
    },
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel",
        "bedrock:InvokeAgent"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "neptune-db:ReadDataViaQuery"
      ],
      "Resource": "arn:aws:neptune-db:*:*:cluster-*/database/*"
    }
  ]
}
```

**API Gateway Authorization:**
- Cognito authorizer for user endpoints
- IAM authorization for service-to-service calls
- API keys for rate limiting
- Resource policies for VPC access

### Data Privacy and Encryption

**Encryption at Rest:**
- DynamoDB encryption using AWS KMS
- S3 bucket encryption (SSE-S3 or SSE-KMS)
- Neptune cluster encryption
- SageMaker training data encryption

**Encryption in Transit:**
- TLS 1.3 for all API endpoints
- VPC endpoints for AWS service communication
- Neptune SSL/TLS connections
- Bedrock API calls over HTTPS

**Data Privacy:**
- GDPR compliance: user data export via DynamoDB export
- Right to deletion: cascade delete across DynamoDB, Neptune, S3
- Data anonymization for RL model training
- PII detection and masking in CloudWatch Logs

### Network Security

**VPC Configuration:**
- Private subnets for Lambda functions
- VPC endpoints for DynamoDB, S3, Bedrock
- Neptune in private subnet with security groups
- NAT Gateway for outbound internet access

**Security Groups:**
```yaml
NeptuneSecurityGroup:
  Type: AWS::EC2::SecurityGroup
  Properties:
    GroupDescription: Security group for Neptune cluster
    VpcId: !Ref VPC
    SecurityGroupIngress:
      - IpProtocol: tcp
        FromPort: 8182
        ToPort: 8182
        SourceSecurityGroupId: !Ref LambdaSecurityGroup
```

**WAF (AWS Web Application Firewall):**
- Rate limiting rules
- SQL injection protection
- XSS protection
- Geo-blocking if needed

### Input Validation and Sanitization

- Validate all user inputs at API Gateway level
- Sanitize text inputs before storing in DynamoDB
- Validate S3 file uploads (type, size, virus scanning with Lambda)
- Parameterized Gremlin queries to prevent injection
- Rate limiting on Bedrock API calls per user

### Compliance and Auditing

**AWS CloudTrail:**
- Log all API calls to AWS services
- Track IAM role assumptions
- Monitor data access patterns
- Compliance reporting

**AWS Config:**
- Track resource configuration changes
- Ensure encryption is enabled
- Validate security group rules
- Compliance rule evaluation

## Future Enhancements

### Advanced AWS-Native Features

**Amazon Bedrock Agents with Tools:**
- Extend Cognitive Governor with custom tools
- Integrate with AWS Lambda for complex actions
- Use Bedrock Agents for multi-step reasoning

**Amazon Neptune ML:**
- Graph neural networks for concept embeddings
- Link prediction for prerequisite relationships
- Node classification for concept difficulty estimation

**Amazon SageMaker Autopilot:**
- Automated RL hyperparameter tuning
- Multi-objective optimization (retention + velocity)
- Automated model retraining pipelines

**Amazon Personalize:**
- Collaborative filtering for concept recommendations
- User segmentation for personalized RL policies
- Real-time recommendations based on similar learners

### Advanced Agentic Capabilities

**Multi-Agent System:**
- Separate agents for scheduling, content generation, and intervention
- Agent coordination via Amazon EventBridge
- Hierarchical RL with meta-agents

**Proactive Learning Paths:**
- Agent predicts optimal learning sequences
- Dynamic curriculum generation
- Adaptive prerequisite priming

**Contextual Awareness:**
- Agent considers time of day, location, device
- Personalized intervention strategies
- Context-aware difficulty adjustment

### Social and Collaborative Features

**Amazon DynamoDB Streams + Lambda:**
- Real-time leaderboards
- Study group synchronization
- Peer progress notifications

**Amazon AppSync (GraphQL):**
- Real-time collaborative graph editing
- Shared concept annotations
- Live study sessions

### Mobile and Edge Computing

**AWS Amplify Mobile:**
- Native iOS and Android apps
- Offline-first with DataStore
- Push notifications via Amazon SNS

**AWS IoT Core:**
- Wearable device integration
- Biometric cognitive load detection
- Smart study environment optimization

### Cost Optimization

**AWS Cost Explorer:**
- Monitor Bedrock API costs
- Optimize DynamoDB capacity modes
- S3 lifecycle policies for old study materials
- Reserved capacity for SageMaker endpoints

**Serverless Optimization:**
- Lambda function memory optimization
- DynamoDB on-demand vs provisioned analysis
- Neptune instance right-sizing
- Bedrock model selection (Nova vs Claude cost/performance)
