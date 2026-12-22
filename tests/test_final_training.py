import unittest
from unittest.mock import patch

import pandas as pd

from src import final_training as ft


class FreezeTests(unittest.TestCase):
    def test_search(self):
        self.assertEqual(len(ft.space("XGB-base")),4)
        self.assertEqual(ft.winner(pd.DataFrame({"candidate":[2,1,1],"ap":[.6,.5,.7]})),1)
        for params in ft.space("XGB-base"):
            pipe=ft.build(params)
            self.assertEqual(pipe[-1].scale_pos_weight,1.)
            self.assertFalse(pipe[0][0].engineered)
            self.assertEqual(pipe[-1].device,"cpu")

    def test_threshold(self):
        self.assertEqual(ft.select([1,0],[.8,.1])[0]["recall75"],.8)
        self.assertEqual(ft.select([1,1,0],[.4,.01,.3])[0]["recall75"],.4)

    def test_freeze_guard(self):
        with patch.object(ft,"load_training") as loader:
            with self.assertRaises(FileExistsError):
                ft.main()
            loader.assert_not_called()

    def test_training_only(self):
        from src.data_split import TRAIN
        with patch("src.preprocessing.load_verified", side_effect=RuntimeError) as loader:
            with self.assertRaises(RuntimeError):
                ft.load_training()
            loader.assert_called_once_with(TRAIN,ft.TRAIN_HASH)
