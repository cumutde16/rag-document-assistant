import unittest
from rag import chunk_text, Chunk, Retriever, evidence_answer, generate_answer
from evaluate import evaluate

class Tests(unittest.TestCase):
    def setUp(self):
        self.r=Retriever([Chunk('a.txt',1,'deployment approval release'),Chunk('b.txt',1,'credential security rotation')])
    def test_overlap(self):
        self.assertEqual([c.text for c in chunk_text('a b c d e','x',3,1)],['a b c','c d e'])
    def test_invalid_chunk(self):
        with self.assertRaises(ValueError): chunk_text('a','x',2,2)
    def test_rank(self):
        self.assertEqual(self.r.search('deployment')[0][0].source,'a.txt')
    def test_unknown(self):
        self.assertEqual(self.r.search('banana'),[])
    def test_citation(self):
        self.assertIn('[a.txt#1]',evidence_answer(self.r.search('deployment')))
    def test_abstain(self):
        self.assertIn('Insufficient',generate_answer('banana',[],'unused'))
    def test_metric(self):
        x=evaluate(self.r,[{'question':'deployment','sources':['a.txt']}],1)
        self.assertEqual(x['mrr'],1)
        self.assertEqual(x['mean_recall'],1)
    def test_duplicate(self):
        with self.assertRaises(ValueError): Retriever([Chunk('a',1,'a'),Chunk('a',1,'b')])
