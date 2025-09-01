import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class TipsDataAnalysis:
    """
    Complete analysis class for tips dataset as per VNIT CSP300 Assignment-2
    """
    
    def __init__(self):
        """Initialize the analysis with tips dataset"""
        # Load the tips dataset from seaborn
        self.df = sns.load_dataset('tips')
        self.df_original = self.df.copy()  # Keep original for reference
        self.df_copy = self.df.copy()  # Working copy for modifications
        
        # Add tip percentage column for analysis
        self.df['tip_percent'] = (self.df['tip'] / self.df['total_bill']) * 100
        self.df_copy['tip_percent'] = (self.df_copy['tip'] / self.df_copy['total_bill']) * 100
        
        print("Tips Dataset Analysis Initialized")
        print(f"Dataset shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
    
    def display_basic_info(self):
        """Display basic information about the dataset"""
        print("\n" + "="*60)
        print("BASIC DATASET INFORMATION")
        print("="*60)
        
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        print("\nDataset Description:")
        print(self.df.describe())
        
        print("\nData types:")
        print(self.df.dtypes)
    
    def remove_duplicates_and_drop_columns(self):
        """Remove duplicates and demonstrate column dropping on copied dataset"""
        print("\n" + "="*60)
        print("DATA CLEANING OPERATIONS")
        print("="*60)
        
        # Check for duplicates
        duplicates_before = self.df_copy.duplicated().sum()
        print(f"Duplicates before cleaning: {duplicates_before}")
        
        # Remove duplicates from copied dataset
        self.df_copy = self.df_copy.drop_duplicates()
        duplicates_after = self.df_copy.duplicated().sum()
        print(f"Duplicates after cleaning: {duplicates_after}")
        
        print(f"Original dataset shape: {self.df_original.shape}")
        print(f"Cleaned dataset shape: {self.df_copy.shape}")
        
        # Demonstrate dropping a column (but keep original intact)
        print(f"\nOriginal columns: {list(self.df_copy.columns)}")
        df_temp = self.df_copy.drop('size', axis=1)  # Example: drop size column
        print(f"After dropping 'size' column: {list(df_temp.columns)}")
        print("Note: Original dataset remains unchanged for analysis")
    
    def create_heatmap(self):
        """Create correlation heatmap"""
        print("\n" + "="*60)
        print("GENERATING HEATMAP")
        print("="*60)
        
        plt.figure(figsize=(10, 8))
        
        # Select only numeric columns for correlation
        numeric_columns = self.df.select_dtypes(include=[np.number])
        correlation_matrix = numeric_columns.corr()
        
        # Create heatmap
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.3f', cbar_kws={"shrink": .8})
        
        plt.title('Correlation Heatmap - Tips Dataset', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        print("Heatmap generated successfully!")
    # TODO: Add outlier detection in next analysis step

    def create_histogram_stackplot_scatter(self):
        """Create histogram, stackplot, and scatter plot"""
        print("\n" + "="*60)
        print("GENERATING MULTIPLE PLOTS")
        print("="*60)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Histogram - Distribution of tips
        axes[0,0].hist(self.df['tip'], bins=20, color='skyblue', alpha=0.7, edgecolor='black')
        axes[0,0].set_title('Distribution of Tips', fontweight='bold')
        axes[0,0].set_xlabel('Tip Amount ($)')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. Scatter plot - Tips vs Total Bill
        scatter = axes[0,1].scatter(self.df['total_bill'], self.df['tip'], 
                                   c=self.df['tip_percent'], cmap='viridis', alpha=0.7)
        axes[0,1].set_title('Tips vs Total Bill', fontweight='bold')
        axes[0,1].set_xlabel('Total Bill ($)')
        axes[0,1].set_ylabel('Tip ($)')
        plt.colorbar(scatter, ax=axes[0,1], label='Tip %')
        
        # 3. Stacked bar plot - Tips by day and time
        pivot_data = self.df.pivot_table(values='tip', index='day', columns='time', aggfunc='mean')
        pivot_data.plot(kind='bar', stacked=True, ax=axes[1,0], color=['lightcoral', 'lightblue'])
        axes[1,0].set_title('Average Tips by Day and Time (Stacked)', fontweight='bold')
        axes[1,0].set_xlabel('Day of Week')
        axes[1,0].set_ylabel('Average Tip ($)')
        axes[1,0].tick_params(axis='x', rotation=45)
        axes[1,0].legend(title='Time')
        
        # 4. Additional histogram - Bill distribution by smoker
        smoker_yes = self.df[self.df['smoker'] == 'Yes']['total_bill']
        smoker_no = self.df[self.df['smoker'] == 'No']['total_bill']
        
        axes[1,1].hist([smoker_no, smoker_yes], bins=15, label=['Non-Smoker', 'Smoker'], 
                      color=['lightgreen', 'salmon'], alpha=0.7, edgecolor='black')
        axes[1,1].set_title('Bill Distribution by Smoking Status', fontweight='bold')
        axes[1,1].set_xlabel('Total Bill ($)')
        axes[1,1].set_ylabel('Frequency')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        print("Multiple plots generated successfully!")
    
    def linear_relationship_analysis(self):
        """Examine linear relationship between tips and total_bill using seaborn"""
        print("\n" + "="*60)
        print("LINEAR RELATIONSHIP ANALYSIS")
        print("="*60)
        
        plt.figure(figsize=(12, 8))
        
        # Create subplots for detailed analysis
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Basic scatter plot with regression line
        sns.regplot(data=self.df, x='total_bill', y='tip', ax=axes[0,0], 
                   scatter_kws={'alpha':0.7}, line_kws={'color':'red'})
        axes[0,0].set_title('Linear Relationship: Tips vs Total Bill', fontweight='bold')
        
        # 2. Regression plot by gender
        sns.scatterplot(data=self.df, x='total_bill', y='tip', hue='sex', ax=axes[0,1])
        sns.regplot(data=self.df, x='total_bill', y='tip', ax=axes[0,1], scatter=False, color='red')
        axes[0,1].set_title('Tips vs Total Bill by Gender', fontweight='bold')
        
        # 3. Regression plot by time
        sns.scatterplot(data=self.df, x='total_bill', y='tip', hue='time', ax=axes[1,0])
        sns.regplot(data=self.df, x='total_bill', y='tip', ax=axes[1,0], scatter=False, color='red')
        axes[1,0].set_title('Tips vs Total Bill by Time', fontweight='bold')
        
        # 4. Residual plot
        sns.residplot(data=self.df, x='total_bill', y='tip', ax=axes[1,1])
        axes[1,1].set_title('Residual Plot', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # Calculate correlation coefficient
        correlation = self.df['total_bill'].corr(self.df['tip'])
        print(f"Correlation coefficient between total_bill and tip: {correlation:.4f}")
        
        # Perform statistical test
        slope, intercept, r_value, p_value, std_err = stats.linregress(self.df['total_bill'], self.df['tip'])
        print(f"Linear regression results:")
        print(f"  Slope: {slope:.4f}")
        print(f"  Intercept: {intercept:.4f}")
        print(f"  R-squared: {r_value**2:.4f}")
        print(f"  P-value: {p_value:.4e}")
    
    def smoker_analysis(self):
        """Analyze if smokers give higher tips as percentage of total bill"""
        print("\n" + "="*60)
        print("SMOKER vs NON-SMOKER ANALYSIS")
        print("="*60)
        
        smoker_stats = self.df.groupby('smoker')['tip_percent'].agg(['mean', 'median', 'std', 'count'])
        print("Tip percentage statistics by smoking status:")
        print(smoker_stats)
        
        # Statistical test
        smoker_tips = self.df[self.df['smoker'] == 'Yes']['tip_percent']
        non_smoker_tips = self.df[self.df['smoker'] == 'No']['tip_percent']
        
        t_stat, p_value = stats.ttest_ind(smoker_tips, non_smoker_tips)
        print(f"\nT-test results:")
        print(f"  T-statistic: {t_stat:.4f}")
        print(f"  P-value: {p_value:.4f}")
        
        # Visualization
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        sns.boxplot(data=self.df, x='smoker', y='tip_percent')
        plt.title('Tip Percentage by Smoking Status', fontweight='bold')
        plt.ylabel('Tip Percentage (%)')
        
        plt.subplot(1, 2, 2)
        sns.violinplot(data=self.df, x='smoker', y='tip_percent')
        plt.title('Tip Percentage Distribution by Smoking Status', fontweight='bold')
        plt.ylabel('Tip Percentage (%)')
        
        plt.tight_layout()
        plt.show()
        
        conclusion = "Smokers" if smoker_stats.loc['Yes', 'mean'] > smoker_stats.loc['No', 'mean'] else "Non-smokers"
        print(f"\nConclusion: {conclusion} give higher tips as a percentage of total bill on average.")
    
    def meal_time_analysis(self):
        """Analyze if tips are larger during lunch or dinner"""
        print("\n" + "="*60)
        print("MEAL TIME ANALYSIS")
        print("="*60)
        
        time_stats = self.df.groupby('time')['tip_percent'].agg(['mean', 'median', 'std', 'count'])
        print("Tip percentage statistics by meal time:")
        print(time_stats)
        
        # Statistical test
        lunch_tips = self.df[self.df['time'] == 'Lunch']['tip_percent']
        dinner_tips = self.df[self.df['time'] == 'Dinner']['tip_percent']
        
        t_stat, p_value = stats.ttest_ind(lunch_tips, dinner_tips)
        print(f"\nT-test results:")
        print(f"  T-statistic: {t_stat:.4f}")
        print(f"  P-value: {p_value:.4f}")
        
        # Visualization
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        sns.boxplot(data=self.df, x='time', y='tip_percent')
        plt.title('Tip Percentage by Meal Time', fontweight='bold')
        plt.ylabel('Tip Percentage (%)')
        
        plt.subplot(1, 2, 2)
        sns.barplot(data=self.df, x='time', y='tip_percent', ci=95)
        plt.title('Average Tip Percentage by Meal Time', fontweight='bold')
        plt.ylabel('Average Tip Percentage (%)')
        
        plt.tight_layout()
        plt.show()
        
        higher_time = "Lunch" if time_stats.loc['Lunch', 'mean'] > time_stats.loc['Dinner', 'mean'] else "Dinner"
        print(f"\nConclusion: Tips are larger during {higher_time} as a percentage of total bill.")
    
    def gender_tipping_analysis(self):
        """Analyze gender-based tipping patterns"""
        print("\n" + "="*60)
        print("GENDER-BASED TIPPING ANALYSIS")
        print("="*60)
        
        gender_stats = self.df.groupby('sex')['tip_percent'].agg(['mean', 'median', 'std', 'count'])
        print("Tip percentage statistics by gender:")
        print(gender_stats)
        
        # Cross-analysis with time
        gender_time_stats = self.df.groupby(['sex', 'time'])['tip_percent'].mean().unstack()
        print(f"\nTip percentage by gender and time:")
        print(gender_time_stats)
        
        # Find which gender tips most between lunch and dinner
        lunch_dinner_diff = {}
        for gender in ['Male', 'Female']:
            if 'Lunch' in gender_time_stats.columns and 'Dinner' in gender_time_stats.columns:
                diff = abs(gender_time_stats.loc[gender, 'Lunch'] - gender_time_stats.loc[gender, 'Dinner'])
                lunch_dinner_diff[gender] = diff
        
        if lunch_dinner_diff:
            most_variable_gender = max(lunch_dinner_diff, key=lunch_dinner_diff.get)
            print(f"\nGender with most variation between lunch and dinner: {most_variable_gender}")
        
        # Visualization
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Overall tip percentage by gender
        plt.subplot(2, 2, 1)
        sns.boxplot(data=self.df, x='sex', y='tip_percent')
        plt.title('Tip Percentage by Gender', fontweight='bold')
        
        # Plot 2: Tip percentage by gender and time
        plt.subplot(2, 2, 2)
        sns.boxplot(data=self.df, x='sex', y='tip_percent', hue='time')
        plt.title('Tip Percentage by Gender and Time', fontweight='bold')
        
        # Plot 3: Average tip by gender and day
        plt.subplot(2, 2, 3)
        gender_day_pivot = self.df.pivot_table(values='tip_percent', index='day', columns='sex', aggfunc='mean')
        sns.heatmap(gender_day_pivot, annot=True, fmt='.1f', cmap='RdYlBu')
        plt.title('Average Tip % by Gender and Day', fontweight='bold')
        
        # Plot 4: Tip distribution by gender
        plt.subplot(2, 2, 4)
        sns.histplot(data=self.df, x='tip_percent', hue='sex', bins=20, alpha=0.7)
        plt.title('Tip Percentage Distribution by Gender', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    def aggregate_analysis(self):
        """Answer aggregate analysis questions"""
        print("\n" + "="*60)
        print("AGGREGATE ANALYSIS")
        print("="*60)
        
        # 1. Average tip amount
        avg_tip = self.df['tip'].mean()
        print(f"1. Average tip amount: ${avg_tip:.2f}")
        
        # 2. Average bill amount
        avg_bill = self.df['total_bill'].mean()
        print(f"2. Average bill amount: ${avg_bill:.2f}")
        
        # 3. Average tip by gender
        avg_tip_by_gender = self.df.groupby('sex')['tip'].mean()
        print(f"3. Average tip by gender:")
        for gender, tip in avg_tip_by_gender.items():
            print(f"   {gender}: ${tip:.2f}")
        
        # 4. Average tip on Sunday by gender
        sunday_tips = self.df[self.df['day'] == 'Sun'].groupby('sex')['tip'].mean()
        print(f"4. Average tip on Sunday by gender:")
        for gender, tip in sunday_tips.items():
            print(f"   {gender}: ${tip:.2f}")
        
        # 5. Party size that gives maximum tip as percent of total bill
        max_tip_by_size = self.df.groupby('size')['tip_percent'].mean()
        max_tip_size = max_tip_by_size.idxmax()
        max_tip_percent = max_tip_by_size.max()
        print(f"5. Party size giving maximum tip percentage: {max_tip_size} people ({max_tip_percent:.2f}%)")
        
        # Display party size analysis
        print(f"\nTip percentage by party size:")
        for size, tip_pct in max_tip_by_size.items():
            print(f"   {size} people: {tip_pct:.2f}%")
    
    def create_box_plots(self):
        """Generate box plots for bill amount by day of week and gender"""
        print("\n" + "="*60)
        print("GENERATING BOX PLOTS")
        print("="*60)
        
        plt.figure(figsize=(15, 10))
        
        # Box plot 1: Average bill amount by day of week
        plt.subplot(2, 2, 1)
        sns.boxplot(data=self.df, x='day', y='total_bill')
        plt.title('Bill Amount by Day of Week', fontweight='bold')
        plt.ylabel('Total Bill ($)')
        
        # Box plot 2: Average bill amount by gender
        plt.subplot(2, 2, 2)
        sns.boxplot(data=self.df, x='sex', y='total_bill')
        plt.title('Bill Amount by Gender', fontweight='bold')
        plt.ylabel('Total Bill ($)')
        
        # Box plot 3: Side by side - Bill amount by day and gender
        plt.subplot(2, 1, 2)
        sns.boxplot(data=self.df, x='day', y='total_bill', hue='sex')
        plt.title('Bill Amount by Day of Week and Gender (Side by Side)', fontweight='bold')
        plt.ylabel('Total Bill ($)')
        plt.legend(title='Gender', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.show()
        
        print("Box plots generated successfully!")
    
    def create_matplotlib_plots(self):
        """Generate the same plots using matplotlib"""
        print("\n" + "="*60)
        print("GENERATING PLOTS USING MATPLOTLIB")
        print("="*60)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Box plot by day using matplotlib
        day_data = [self.df[self.df['day'] == day]['total_bill'].values for day in self.df['day'].unique()]
        day_labels = list(self.df['day'].unique())
        
        axes[0,0].boxplot(day_data, labels=day_labels)
        axes[0,0].set_title('Bill Amount by Day (Matplotlib)', fontweight='bold')
        axes[0,0].set_ylabel('Total Bill ($)')
        axes[0,0].grid(True, alpha=0.3)
        
        # 2. Box plot by gender using matplotlib
        male_bills = self.df[self.df['sex'] == 'Male']['total_bill'].values
        female_bills = self.df[self.df['sex'] == 'Female']['total_bill'].values
        
        axes[0,1].boxplot([male_bills, female_bills], labels=['Male', 'Female'])
        axes[0,1].set_title('Bill Amount by Gender (Matplotlib)', fontweight='bold')
        axes[0,1].set_ylabel('Total Bill ($)')
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. Bar plot - Average bill by day
        day_avg = self.df.groupby('day')['total_bill'].mean()
        axes[1,0].bar(day_avg.index, day_avg.values, color='lightblue', edgecolor='navy')
        axes[1,0].set_title('Average Bill by Day (Matplotlib)', fontweight='bold')
        axes[1,0].set_ylabel('Average Bill ($)')
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. Scatter plot with custom colors
        colors = ['red' if x == 'Male' else 'blue' for x in self.df['sex']]
        scatter = axes[1,1].scatter(self.df['total_bill'], self.df['tip'], c=colors, alpha=0.6)
        axes[1,1].set_title('Tips vs Bill (Matplotlib)', fontweight='bold')
        axes[1,1].set_xlabel('Total Bill ($)')
        axes[1,1].set_ylabel('Tip ($)')
        axes[1,1].grid(True, alpha=0.3)
        
        # Create custom legend for scatter plot
        red_patch = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8, label='Male')
        blue_patch = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=8, label='Female')
        axes[1,1].legend(handles=[red_patch, blue_patch])
        
        plt.tight_layout()
        plt.show()
        
        print("Matplotlib plots generated successfully!")
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        print("\n" + "="*80)
        print("COMPREHENSIVE ANALYSIS SUMMARY REPORT")
        print("="*80)
        
        print(f"""
DATASET OVERVIEW:
- Total records: {len(self.df)}
- Total columns: {len(self.df.columns)}
- Date range: Restaurant tips data
- Missing values: {self.df.isnull().sum().sum()}

KEY FINDINGS:

1. BASIC STATISTICS:
   - Average tip: ${self.df['tip'].mean():.2f}
   - Average bill: ${self.df['total_bill'].mean():.2f}
   - Average tip percentage: {self.df['tip_percent'].mean():.2f}%

2. CORRELATION ANALYSIS:
   - Tips and total bill correlation: {self.df['total_bill'].corr(self.df['tip']):.4f}
   - Strong positive correlation indicates higher bills lead to higher tips

3. SMOKER ANALYSIS:
   - Smokers tip percentage: {self.df[self.df['smoker']=='Yes']['tip_percent'].mean():.2f}%
   - Non-smokers tip percentage: {self.df[self.df['smoker']=='No']['tip_percent'].mean():.2f}%

4. GENDER ANALYSIS:
   - Male average tip: ${self.df[self.df['sex']=='Male']['tip'].mean():.2f}
   - Female average tip: ${self.df[self.df['sex']=='Female']['tip'].mean():.2f}

5. TIME ANALYSIS:
   - Lunch tip percentage: {self.df[self.df['time']=='Lunch']['tip_percent'].mean():.2f}%
   - Dinner tip percentage: {self.df[self.df['time']=='Dinner']['tip_percent'].mean():.2f}%

6. PARTY SIZE ANALYSIS:
   - Best tipping party size: {self.df.groupby('size')['tip_percent'].mean().idxmax()} people
   - Highest tip percentage: {self.df.groupby('size')['tip_percent'].mean().max():.2f}%
        """)
        
        print("\nANALYSIS COMPLETED SUCCESSFULLY!")
        print("All visualizations and statistical analyses have been generated.")
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("STARTING COMPREHENSIVE TIPS DATASET ANALYSIS")
        print("="*80)
        
        # Execute all analysis steps
        self.display_basic_info()
        self.remove_duplicates_and_drop_columns()
        self.create_heatmap()
        self.create_histogram_stackplot_scatter()
        self.linear_relationship_analysis()
        self.smoker_analysis()
        self.meal_time_analysis()
        self.gender_tipping_analysis()
        self.aggregate_analysis()
        self.create_box_plots()
        self.create_matplotlib_plots()
        self.generate_summary_report()

# Main execution
if __name__ == "__main__":
    # Initialize analysis
    analysis = TipsDataAnalysis()
    
    # Run complete analysis
    analysis.run_complete_analysis()
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE - Ready for JIRA tracking and evaluation!")
    print(f"{'='*80}")