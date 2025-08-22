import pandas as pd
import sys
import os
import argparse

from metrics import Metrics


parser = argparse.ArgumentParser()


parser.add_argument("-i", "--id_file", help="file with the empiar dataset ids and the particle sizes", required=True, type=str)

parser.add_argument("-t", "--truth_dir", help="directory containing the ground truth particle coordinates", required=True, type=str)

parser.add_argument("-p", "--pred_dir", help="directory containing the predicted particle coordinates", default="", type=str)

args  = parser.parse_args()

if __name__ == '__main__':


    cryoppp_ids = pd.read_csv(args.id_file)
    os.remove("average_metric.csv")
    for i in range(len(cryoppp_ids)):
        print(cryoppp_ids['id'][i])
        truth_dir = f"{args.truth_dir}/{cryoppp_ids['id'][i]}/"
        pred_dir = f"{args.pred_dir}{cryoppp_ids['id'][i]}/CBOX/"
        Metrics(truth_dir, pred_dir, cryoppp_ids['particle_size'][i], 
        cryoppp_ids['id'][i], "average_metric")


