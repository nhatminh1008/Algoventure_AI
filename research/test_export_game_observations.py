import hashlib
import unittest

from export_game_observations import question_id, transform, transform_all
from game_training_catalog import BUBBLE_CONTRACT, BUBBLE_DESCENDING_CONTRACT
from prepare_game_dataset import select_training_rows


class ExportTests(unittest.TestCase):
    def row(self, qa=False):
        return dict(userId="private-user", attemptId="private-attempt", sequence=1, isQa=qa,
                    metadata=dict(engineVersion="bubble-v1", source="classroom", activity="supplementary",
                                  exerciseId="bubble-short-v1"),
                    evaluation=dict(firstResponse=True, correct=False, kcId="bubble.next_swap.v1",
                                    before=dict(items=[dict(value=4), dict(value=-1)], pair=0, end=1, **{"pass": 0})))

    def test_randomized_tree_context_survives_export_without_copying_the_board(self):
        row = self.row()
        row["lessonId"] = "tree-bfs"
        row["metadata"].update(engineVersion="gameplay-v1", difficulty="hard")
        row["evaluation"].update(lessonId="tree-bfs", kcId="tree-bfs.next_action.v1",
            encodingVersion="game-state-v1", predictionTarget="next_action",
            questionId="game-state-v1:" + "a" * 64, serverVerified=True, inputVerified=True,
            inputProvenance="server_challenge", treeTraversal=dict(stage=2, order="right-first", nodeCount=9),
            inputSnapshot={"rounds": [{"nodes": {"0": 20}}]})
        observations, _ = transform_all([row], b"key")
        self.assertEqual(observations[0]["treeTraversal"], dict(stage=2, order="right-first", nodeCount=9))
        self.assertNotIn("inputSnapshot", observations[0])

    def test_matches_java_canonical_encoding(self):
        board = self.row()["evaluation"]["before"]
        self.assertEqual(question_id(board), "bubble-board-v1:" + hashlib.sha256(b"4,-1|0|1|0").hexdigest())

    def test_bubble_export_and_training_keep_sort_directions_separate(self):
        ascending, descending = self.row(), self.row()
        board = ascending["evaluation"]["before"]
        descending["attemptId"] = "descending-attempt"
        for row in (ascending, descending):
            row["evaluation"].update(serverVerified=True, inputVerified=True, inputProvenance="server_challenge")
        descending["evaluation"].update(encodingVersion=BUBBLE_DESCENDING_CONTRACT[0],
                                        predictionTarget=BUBBLE_DESCENDING_CONTRACT[1],
                                        questionId=question_id(board))
        rows = [ascending, descending]

        default, summary = transform(rows, b"key")
        self.assertEqual([row["questionId"] for row in default], [question_id(board)])
        self.assertEqual(summary["excludedOutOfScopeObservations"], 1)

        only_descending, _ = transform(rows, b"key", encoding_version=BUBBLE_DESCENDING_CONTRACT[0])
        self.assertEqual([row["questionId"] for row in only_descending],
                         [question_id(board, BUBBLE_DESCENDING_CONTRACT[0])])

        observations, report = transform_all(rows, b"key")
        self.assertCountEqual(observations, default + only_descending)
        self.assertEqual({(r["encodingVersion"], r["predictionTarget"]) for r in report["contracts"]},
                         {BUBBLE_CONTRACT, BUBBLE_DESCENDING_CONTRACT})
        selected, excluded = select_training_rows(observations, ["bubble"])
        self.assertEqual(selected[BUBBLE_CONTRACT], default)
        self.assertEqual(excluded, {"unsupported_contract": 1})

    def test_bubble_metadata_direction_is_only_a_fallback_for_missing_encoding(self):
        metadata_only, explicit, unknown = self.row(), self.row(), self.row()
        metadata_only["metadata"]["sortOrder"] = "descending"
        explicit["attemptId"] = "explicit-encoding"
        explicit["metadata"]["sortOrder"] = "descending"
        explicit["evaluation"]["encodingVersion"] = BUBBLE_CONTRACT[0]
        unknown["evaluation"]["encodingVersion"] = "future-bubble-version"

        observations, report = transform_all([metadata_only, explicit, unknown], b"key")
        self.assertCountEqual([r["encodingVersion"] for r in observations],
                              [BUBBLE_CONTRACT[0], BUBBLE_DESCENDING_CONTRACT[0]])
        self.assertEqual(report["excludedObservations"], {"unsupported_contract": 1})

    def test_qa_exclusion_and_private_identifiers(self):
        observations, report = transform([self.row(), self.row(True)], b"test-key")
        self.assertEqual(len(observations), 1)
        self.assertEqual(report["excludedQaObservations"], 1)
        self.assertFalse(report["trainingApproved"])
        self.assertNotIn("private", str(observations))
        self.assertEqual(observations[0]["activity"], "supplementary")
        self.assertEqual(observations[0]["response"], 0)
        self.assertEqual(observations, transform([self.row()], b"test-key")[0])
        self.assertNotEqual(observations[0]["learnerId"], transform([self.row()], b"other-key")[0][0]["learnerId"])

    def test_retries_and_duplicates_rejected(self):
        retry = self.row()
        retry["evaluation"]["firstResponse"] = False
        with self.assertRaises(ValueError):
            transform([retry], b"test")
        with self.assertRaises(ValueError):
            transform([self.row(), self.row()], b"test")

    def test_attempt_counts_use_learner_and_client_attempt_composite_identity(self):
        first, second = self.row(), self.row()
        second["userId"] = "another-private-user"
        observations, report = transform([first, second], b"test")
        self.assertEqual(2, report["learners"])
        self.assertEqual(2, report["attempts"])
        self.assertEqual(2, len(observations))

    def test_generic_skill_requires_server_verification_and_preserves_order(self):
        def graph(sequence, arrival):
            row = self.row()
            row.update(sequence=sequence, arrival=arrival)
            row["metadata"] = dict(engineVersion="graph-v2", source="map")
            row["evaluation"] = dict(firstResponse=True, correct=sequence == 1,
                                     kcId="graph.bfs.next_node.v1", serverVerified=True,
                                     encodingVersion="game-state-v1", predictionTarget="next_action",
                                     questionId="game-state-v1:" + hashlib.sha256(str(sequence).encode()).hexdigest())
            return row
        rows = [graph(2, "2026-11-02T00:00:02Z"), graph(1, "2026-11-02T00:00:01Z")]
        observations, report = transform(rows, b"key", encoding_version="game-state-v1",
                                         prediction_target="next_action")
        self.assertEqual([row["sequence"] for row in observations], [1, 2])
        self.assertEqual(report["encodingVersion"], "game-state-v1")
        rows[0]["evaluation"]["serverVerified"] = False
        with self.assertRaises(ValueError):
            transform(rows, b"key", encoding_version="game-state-v1", prediction_target="next_action")

    def test_all_contracts_report_missing_lessons_and_input_trust(self):
        graph = self.row()
        graph["attemptId"] = "graph-attempt"
        graph["lessonId"] = "graph-basics"
        graph["metadata"] = dict(engineVersion="gameplay-v1", lessonId="graph-basics", source="map")
        graph["evaluation"] = dict(firstResponse=True, correct=False, serverVerified=True,
            inputVerified=False, inputProvenance="validated_client_snapshot", lessonId="graph-basics",
            kcId="graph-basics.next_action.v1", encodingVersion="game-state-v1",
            predictionTarget="next_action", questionId="game-state-v1:" + "a" * 64)
        retry = {**graph, "sequence": 2, "evaluation": {**graph["evaluation"], "firstResponse": False}}
        ungraded = {**graph, "sequence": 3, "evaluation": {**graph["evaluation"], "serverVerified": False}}
        observations, report = transform_all([self.row(), graph, retry, ungraded], b"key",
                                             expected_lessons=["bubble", "graph-basics", "matrix"])
        self.assertEqual(2, len(observations))
        self.assertEqual(2, len(report["contracts"]))
        coverage = {row["lessonId"]: row for row in report["lessonCoverage"]}
        self.assertEqual("no_verified_observations", coverage["matrix"]["reasonCode"])
        self.assertEqual({"validated_client_snapshot": 1}, coverage["graph-basics"]["inputProvenanceCounts"])
        self.assertFalse(coverage["graph-basics"]["trainingApproved"])
        self.assertEqual(1, report["excludedObservations"]["not_server_graded"])
        self.assertEqual(1, report["excludedObservations"]["not_first_response"])

    def test_collection_ordering_projects_the_board_before_the_action(self):
        row = self.row()
        row["metadata"].update(engineVersion="gameplay-v1", lessonId="stack-mixed", difficulty="hard")
        row["evaluation"] = dict(
            firstResponse=True, correct=False, serverVerified=True, inputVerified=True,
            inputProvenance="server_challenge", lessonId="stack-mixed", kcId="stack-mixed.next_action.v1",
            encodingVersion="game-state-v1", predictionTarget="next_action", questionId="game-state-v1:" + "a" * 64,
            inputSnapshot=dict(sortOrder="descending", input=list(range(8)), cards=[0, 2, 4]))
        observations, _ = transform_all([row], b"key")
        result = observations[0]
        self.assertEqual(result["mixedOrdering"], dict(sortOrder="descending", deckSize=8, cardsInPlay=3))
        self.assertEqual(result["questionId"], row["evaluation"]["questionId"])
        self.assertEqual(result["response"], 0)
        self.assertNotIn("inputSnapshot", result)


if __name__ == "__main__":
    unittest.main()
