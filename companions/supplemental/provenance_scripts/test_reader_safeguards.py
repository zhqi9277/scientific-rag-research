import copy
import unittest

from common import OUT, jsonl, read
from reader_run import flags, request_for, request_hash


class ReaderSafeguards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = read(OUT / "reader_protocol.json")
        cls.rows = jsonl(OUT / "reader_inputs.jsonl")

    def test_complete_matched_query_population_and_budget(self):
        self.assertEqual(len(self.rows), 1312 * 6)
        by_query = {}
        for row in self.rows:
            by_query.setdefault(row["query_id"], set()).add(row["arm"])
            self.assertLessEqual(row["source_payload_tokens"], 2048)
            self.assertTrue(row["context"].strip())
        self.assertEqual(len(by_query), 1312)
        self.assertTrue(all(len(a) == 6 for a in by_query.values()))

    def test_private_evaluation_fields_cannot_enter_request(self):
        row = copy.deepcopy(self.rows[0])
        request = request_for(row, self.p["models"][0], self.p)
        row.update({"first_reference": "PRIVATE_SENTINEL", "replayed_metrics": {"gold": "PRIVATE_SENTINEL"}})
        self.assertEqual(request, request_for(row, self.p["models"][0], self.p))
        self.assertNotIn("PRIVATE_SENTINEL", str(request))
        self.assertNotEqual(request_hash(request), request_hash(request_for(row, self.p["models"][1], self.p)))

    def test_output_flags_do_not_repair_or_hide_bad_citations(self):
        raw = "Answer: example\nCitations: [E999]"
        outcome = flags(raw, {"finish_reason": "stop"}, {"model": "m"}, {"model": "m"}, ["E1"])
        self.assertIn("unknown_citation_label", outcome)
        self.assertEqual(raw, "Answer: example\nCitations: [E999]")


if __name__ == "__main__":
    unittest.main()
