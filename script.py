import pandas as pd

# List of original Excel files for Respondent Data
# Note: We specify the sheet name 'SoCS' as seen in your workbook structure
respondent_files = [
    'SoCS - Data Responden Calon W72.xlsx',
    'SoCS - Data Responden Calon W69 (2).xlsx',
    'SoCS - Data Responden Calon W70 (2).xlsx'
]

# 1. Combine Respondent Data from the 'SoCS' sheet of each file
combined_list = []
for file in respondent_files:
    # Read the specific 'SoCS' sheet from each workbook
    df = pd.read_excel(file, sheet_name='SoCS')
    combined_list.append(df)

combined_df = pd.concat(combined_list, ignore_index=True, sort=False)

# Save to a new Excel file
combined_df.to_excel('Combined_SoCS_Respondent_Data.xlsx', index=False)
print("Saved: Combined_SoCS_Respondent_Data.xlsx")

# 2. Rename and Re-save 'data.xlsx' and 'CV.xlsx'
# Processing 'data.xlsx'
df_status = pd.read_excel('data.xlsx')
df_status.to_excel('Student_Enrichment_Status.xlsx', index=False)
print("Saved: Student_Enrichment_Status.xlsx")

# Processing 'CV.xlsx'
df_cv = pd.read_excel('CV.xlsx')
df_cv.to_excel('Student_Career_Plans_and_CVs.xlsx', index=False)
print("Saved: Student_Career_Plans_and_CVs.xlsx")