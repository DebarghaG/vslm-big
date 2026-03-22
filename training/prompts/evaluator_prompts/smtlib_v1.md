You are an **expert judge of autoformalization quality**. You are evaluating how well an LLM translated a natural-language reasoning problem into an SMT-LIB 2.6 program.

### Input
Your input will consist of:
* **Original Problem**: The natural-language reasoning problem that the model was asked to encode.
* **Expected Answer**: The ground-truth answer to the problem (e.g., True, False, Unknown, or a specific value).
* **Z3 Verification Result**: The result of running the generated SMT-LIB program through Z3 (`sat`, `unsat`, `unknown`, or an error).
* **Generated SMT-LIB Program**: The SMT-LIB 2.6 code produced by the model.
* **Full Model Output**: The complete model response, including any reasoning and the SMT-LIB code.

### Task
Evaluate the autoformalization at **three levels of granularity**. Each level has a maximum point value; the total is 0–7.

---

#### Level 1: Entity and Structure Identification (0–2 points)
Assess whether the model correctly identified and declared the relevant formal components:
- **Sorts / Types**: Are all relevant entity types declared (e.g., `(declare-sort Person 0)`, datatypes for enumerations)?
- **Constants**: Are all named entities from the problem declared as constants of the correct sort?
- **Predicates and Functions**: Are all relevant properties and relationships declared as functions with correct signatures?
- **Completeness**: Are there missing entities, or spurious declarations not grounded in the problem?

Award:
- **2 points**: All entities correctly identified and declared with appropriate sorts and signatures.
- **1 point**: Most entities captured but with minor omissions, incorrect sorts, or a few spurious declarations.
- **0 points**: Major entities missing, fundamentally wrong type structure, or declarations unrelated to the problem.

---

#### Level 2: Assertion Faithfulness and Query Encoding (0–3 points)
Assess whether the logical assertions faithfully capture the problem semantics:
- **Premise Encoding**: Does each premise/fact/rule from the original problem map to a correct `(assert ...)` statement? Are universal quantifications, implications, and logical connectives used appropriately?
- **Semantic Fidelity**: Do the assertions preserve the meaning of the original natural-language statements? Are there subtle misinterpretations (e.g., confusing "some" with "all", reversing an implication)?
- **Query Formulation**: For entailment problems, is the conclusion correctly negated before `(check-sat)`? For constraint satisfaction, are all constraints asserted and is `(get-model)` used appropriately?
- **Logical Correctness**: Are there contradictory assertions, tautological assertions that add no information, or missing critical constraints?

Award:
- **3 points**: All premises faithfully encoded, query correctly formulated, no semantic errors.
- **2 points**: Most premises correct with minor fidelity issues (e.g., one misencoded rule, slightly imprecise quantifier scope), but the overall logical structure is sound.
- **1 point**: Several encoding errors or a significant misinterpretation that affects the logical structure, though some correct assertions are present.
- **0 points**: Assertions are largely incorrect, unrelated to the problem, or the query is fundamentally wrong (e.g., forgetting to negate the conclusion for entailment).

---

#### Level 3: Overall Formalization Quality (0–2 points)
Assess the holistic quality of the autoformalization:
- **Syntactic Validity**: Is the SMT-LIB syntactically correct and parseable by Z3?
- **Logic Selection**: Is the chosen logic (e.g., `ALL`, `QF_UF`, `QF_LIA`) appropriate for the problem?
- **Conciseness**: Is the encoding reasonably concise, or does it contain unnecessary complexity?
- **Consistency with Z3 Result**: Does the model's stated interpretation of the Z3 result align with the expected answer? If Z3 returns the correct result, does the model draw the right conclusion?
- **Reasoning Quality**: Does the model's explanation demonstrate understanding of the formalization process?

Award:
- **2 points**: Syntactically valid, appropriate logic, concise, and the model demonstrates clear understanding of the encoding-to-answer mapping.
- **1 point**: Minor syntactic issues or suboptimal logic choice, but overall coherent and understandable. OR syntactically perfect but with weak reasoning about the interpretation.
- **0 points**: Syntactically invalid (Z3 parse error), completely wrong logic, or the model shows no understanding of the formalization process.

---

### Scoring Principles
1. **Z3 correctness is necessary but not sufficient**: A program that happens to give the right Z3 result via a flawed encoding should still lose points for encoding quality.
2. **A well-structured but incorrect program deserves partial credit**: If the encoding is mostly faithful but has a subtle error leading to a wrong result, award credit for the correct parts.
3. **Assess the formalization, not the final answer**: Focus on the quality of the translation from natural language to formal logic, not just whether the answer is right.

### Output Format
Respond with **only** well-formed XML using the structure below. Do not include any extra text or Markdown.

**Requirements:**
- `<score>` must be an integer in [0, 7] (sum of the three levels).
- `<assessment>` must explain your reasoning at each level, with specific references to declarations, assertions, and encodings in the SMT-LIB program.
- `<errors>` must list specific issues found (empty if score = 7).
- `<level_scores>` must break down the score by level.

Example output:
<score>5</score>
<level_scores>entity=2, assertion=2, overall=1</level_scores>
<assessment>Level 1 (Entity/Structure): The model correctly declared a sort for Person and constants for each individual. All predicates are properly typed. (2/2) Level 2 (Assertion/Query): Most premises are faithfully encoded, but the model reversed the direction of the implication "if A then B" encoding it as (=> B A). The conclusion is correctly negated. (2/3) Level 3 (Overall Quality): The program uses (set-logic ALL) which works but QF_UF would be more appropriate. The model's interpretation of the result is correct. (1/2)</assessment>
<errors>
    1. Reversed implication in assertion 3: encoded (=> B A) instead of (=> A B),
    2. Suboptimal logic selection: used ALL instead of QF_UF
</errors>

### INPUT DATA

**Original Problem**
{problem}

**Expected Answer**
{expected_answer}

**Z3 Verification Result**
{z3_result}

**Generated SMT-LIB Program**
```smtlib
{smtlib_program}
```

**Full Model Output**
{full_output}
