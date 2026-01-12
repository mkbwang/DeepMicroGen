import pandas as pd 
import os
import sys
import numpy as np

filename = sys.argv[1]
output_filename = "input_abundance_profiles.csv"

data = pd.read_csv(filename)
# retrieve the first column which contains the OTU name
otu_column_name = data.columns.tolist()[0] 
otus = data[otu_column_name].tolist()
# keep the phylum name only
phylum_list = [ otu.split('|')[1] for otu in otus]
data["phylum"] = phylum_list 

# count the number of unique phyla
phylum_uniq_list, phylum_otu_count_list = np.unique(phylum_list, return_counts=True)
phylum_uniq_list = list(phylum_uniq_list)
phylum_otu_count_list = list(phylum_otu_count_list)


phylum_otu_count_df = pd.DataFrame({'phylum' : phylum_uniq_list, 'otu_count' : phylum_otu_count_list})
phylum_otu_count_df = phylum_otu_count_df.sort_values(by="otu_count", ascending = False)
phylum_otu_count_df.reset_index(inplace = True, drop = True)

final_data_df = pd.DataFrame()
for i in range(len(phylum_otu_count_df)) : 
	tmp_phylum = data[data["phylum"] == phylum_otu_count_df["phylum"][i]]
	tmp_phylum.set_index(otu_column_name, inplace = True, drop= True)
	del tmp_phylum["phylum"]
	colnames = tmp_phylum.columns.tolist()
	tmp_phylum = tmp_phylum.T
	# calculate spearman correlation between each OTU and other OTUs within the same phylum
	tmp_phylum_corr = tmp_phylum.corr(method = 'spearman')
	tmp_phylum_otu_list = tmp_phylum_corr.index.tolist()
	
	# calculate the geometric mean of the absolute spearman correlation for each OTU
	tmp_phylum_otu_corr_list = np.prod(np.abs(tmp_phylum_corr), axis=1) # spearman correlation product
	tmp_phylum_otu_corr_list = tmp_phylum_otu_corr_list ** (1/tmp_phylum_corr.shape[0])
	# sort OTU by correlation
	tmp_phylum_otu_corr_df = pd.DataFrame({'otu' : tmp_phylum_otu_list, 'corr' : tmp_phylum_otu_corr_list})
	tmp_phylum_otu_corr_df = tmp_phylum_otu_corr_df.sort_values(by = 'corr', ascending = False)
	tmp_data_based_on_corr = pd.merge(tmp_phylum_otu_corr_df, data, left_on = "otu", right_on = otu_column_name)
	del tmp_data_based_on_corr["corr"]
	del tmp_data_based_on_corr[otu_column_name]
	del tmp_data_based_on_corr["phylum"]
	tmp_data_based_on_corr["cluster"] = i
	final_data_df = pd.concat([final_data_df, tmp_data_based_on_corr], axis = 0)	

final_data_df.to_csv(output_filename, mode = "w", index = False)

