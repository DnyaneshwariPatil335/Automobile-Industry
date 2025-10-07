import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set page configuration
st.set_page_config(
    page_title="Automobile Market Analysis",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Title and description
    st.markdown('<h1 class="main-header">🚗 Automobile Market Analysis Dashboard</h1>', unsafe_allow_html=True)
   
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    sections = [
        "Data Overview",
        "Vehicle Analysis",
        "Consumer Analysis",
        "Business Analysis",
        "Customer Segmentation",
        "Business Intelligence",
        "City Analysis",
        "Revenue Prediction",
        "Comprehensive Dashboard"
    ]
    selected_section = st.sidebar.selectbox("Select Section", sections)
   
    # Load data
    @st.cache_data
    def load_data():
        try:
            df = pd.read_excel(r"C:\\Users\\dnyan\\Downloads\\vehicle_sales_with_customers.xlsx")
           
            # Data preprocessing
            df['Purchase_Date'] = pd.to_datetime(df['Purchase_Date'])
            df['Purchase_Year'] = df['Purchase_Date'].dt.year
            df['Purchase_Month'] = df['Purchase_Date'].dt.month
            df['Purchase_Quarter'] = df['Purchase_Date'].dt.quarter

            # Create age groups
            def create_age_groups(age):
                if age <= 25:
                    return '18-25'
                elif age <= 35:
                    return '26-35'
                elif age <= 45:
                    return '36-45'
                elif age <= 55:
                    return '46-55'
                else:
                    return '56+'

            df['Age_Group'] = df['Age'].apply(create_age_groups)

            # Create price segments
            def create_price_segment(price):
                if price <= 1000000:
                    return 'Budget'
                elif price <= 2000000:
                    return 'Mid-Range'
                elif price <= 3000000:
                    return 'Premium'
                else:
                    return 'Luxury'

            df['Price_Segment'] = df['Selling_Price'].apply(create_price_segment)
           
            return df
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return None
   
    df = load_data()
   
    if df is None:
        st.error("Failed to load data. Please check the file path and try again.")
        return

    # Data Overview Section
    if selected_section == "Data Overview":
        st.markdown('<h2 class="section-header">📊 Data Overview</h2>', unsafe_allow_html=True)
       
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", len(df))
        with col2:
            st.metric("Date Range", f"{df['Purchase_Date'].min().date()} to {df['Purchase_Date'].max().date()}")
        with col3:
            st.metric("Total Revenue", f"₹{df['Revenue'].sum()/1e7:.2f} Cr")
        with col4:
            st.metric("Average Price", f"₹{df['Selling_Price'].mean():,.0f}")
       
        st.subheader("Dataset Information")
        st.write(f"**Shape:** {df.shape}")
       
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("First 5 Rows")
            st.dataframe(df.head())
        with col2:
            st.subheader("Data Types")
            st.dataframe(pd.DataFrame(df.dtypes, columns=['Data Type']))
       
        st.subheader("Missing Values")
        missing_data = pd.DataFrame(df.isnull().sum(), columns=['Missing Values'])
        st.dataframe(missing_data)

    # Vehicle Analysis Section
    elif selected_section == "Vehicle Analysis":
        st.markdown('<h2 class="section-header">🚙 Vehicle Market Share Analysis</h2>', unsafe_allow_html=True)
       
        def plot_vehicle_analysis():
            # Create individual plots
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # 1.1 Vehicle Type Market Share
                vehicle_type_share = df['Vehicle_Type'].value_counts().reset_index()
                vehicle_type_share.columns = ['Vehicle_Type', 'Count']
                fig1 = px.pie(vehicle_type_share, values='Count', names='Vehicle_Type', 
                             title='Market Share by Vehicle Type')
                fig1.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig1, use_container_width=True)
                
            with col2:
                # 1.2 Vehicle Category Market Share
                category_share = df['Vehicle_Category'].value_counts().reset_index()
                category_share.columns = ['Vehicle_Category', 'Count']
                fig2 = px.bar(category_share, x='Vehicle_Category', y='Count',
                             title='Market Share by Vehicle Category',
                             color='Vehicle_Category')
                fig2.update_layout(showlegend=False)
                st.plotly_chart(fig2, use_container_width=True)
                
            with col3:
                # 1.3 Top 10 Models by Sales
                top_models = df['Model_Name'].value_counts().head(10).reset_index()
                top_models.columns = ['Model_Name', 'Count']
                fig3 = px.bar(top_models, y='Model_Name', x='Count',
                             title='Top 10 Models by Units Sold',
                             orientation='h', color='Count')
                fig3.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig3, use_container_width=True)
            
            col4, col5, col6 = st.columns(3)
            
            with col4:
                # 1.4 Fuel Type Distribution
                fuel_share = df['Fuel_Type'].value_counts().reset_index()
                fuel_share.columns = ['Fuel_Type', 'Count']
                fig4 = px.pie(fuel_share, values='Count', names='Fuel_Type',
                             title='Market Share by Fuel Type')
                fig4.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig4, use_container_width=True)
                
            with col5:
                # 1.5 Transmission Type
                transmission_share = df['Transmission'].value_counts().reset_index()
                transmission_share.columns = ['Transmission', 'Count']
                fig5 = px.bar(transmission_share, x='Transmission', y='Count',
                             title='Market Share by Transmission Type',
                             color='Transmission')
                fig5.update_layout(showlegend=False)
                st.plotly_chart(fig5, use_container_width=True)
                
            with col6:
                # 1.6 Price Segment Distribution
                price_segment_share = df['Price_Segment'].value_counts().reset_index()
                price_segment_share.columns = ['Price_Segment', 'Count']
                fig6 = px.bar(price_segment_share, x='Price_Segment', y='Count',
                             title='Market Share by Price Segment',
                             color='Price_Segment')
                fig6.update_layout(showlegend=False)
                st.plotly_chart(fig6, use_container_width=True)

        plot_vehicle_analysis()

    # Consumer Analysis Section
    elif selected_section == "Consumer Analysis":
        st.markdown('<h2 class="section-header">👥 Consumer Demographics Analysis</h2>', unsafe_allow_html=True)
       
        def plot_consumer_analysis():
            # Create individual plots
            col1, col2, col3 = st.columns(3)
            
            with col1:
                # 2.1 Age Group Distribution
                age_group_share = df['Age_Group'].value_counts().sort_index().reset_index()
                age_group_share.columns = ['Age_Group', 'Count']
                fig1 = px.bar(age_group_share, x='Age_Group', y='Count',
                             title='Customer Distribution by Age Group',
                             color='Age_Group')
                fig1.update_layout(showlegend=False)
                st.plotly_chart(fig1, use_container_width=True)
                
            with col2:
                # 2.2 Income Bracket Distribution
                income_share = df['Income_Bracket'].value_counts().reset_index()
                income_share.columns = ['Income_Bracket', 'Count']
                fig2 = px.pie(income_share, values='Count', names='Income_Bracket',
                             title='Customer Distribution by Income Bracket')
                fig2.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig2, use_container_width=True)
                
            with col3:
                # 2.3 Marital Status
                marital_share = df['Marital_Status'].value_counts().reset_index()
                marital_share.columns = ['Marital_Status', 'Count']
                fig3 = px.bar(marital_share, x='Marital_Status', y='Count',
                             title='Customer Distribution by Marital Status',
                             color='Marital_Status')
                fig3.update_layout(showlegend=False)
                st.plotly_chart(fig3, use_container_width=True)
            
            col4, col5, col6 = st.columns(3)
            
            with col4:
                # 2.4 Gender Distribution
                gender_share = df['Gender'].value_counts().reset_index()
                gender_share.columns = ['Gender', 'Count']
                fig4 = px.pie(gender_share, values='Count', names='Gender',
                             title='Customer Distribution by Gender')
                fig4.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig4, use_container_width=True)
                
            with col5:
                # 2.5 Occupation Distribution
                occupation_share = df['Occupation'].value_counts().reset_index()
                occupation_share.columns = ['Occupation', 'Count']
                fig5 = px.bar(occupation_share, y='Occupation', x='Count',
                             title='Customer Distribution by Occupation',
                             orientation='h', color='Count')
                fig5.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig5, use_container_width=True)
                
            with col6:
                # 2.6 City-wise Distribution
                city_share = df['City'].value_counts().head(10).reset_index()
                city_share.columns = ['City', 'Count']
                fig6 = px.bar(city_share, x='City', y='Count',
                             title='Top 10 Cities by Customer Count',
                             color='City')
                fig6.update_layout(xaxis_tickangle=-45, showlegend=False)
                st.plotly_chart(fig6, use_container_width=True)

        plot_consumer_analysis()

    # Business Analysis Section
    elif selected_section == "Business Analysis":
        st.markdown('<h2 class="section-header">💼 Sales Channel & Business Analysis</h2>', unsafe_allow_html=True)
       
        def plot_business_analysis():
            # Create individual plots
            col1, col2 = st.columns(2)
            
            with col1:
                # 3.1 Seller Type Distribution
                seller_share = df['Seller_Type'].value_counts().reset_index()
                seller_share.columns = ['Seller_Type', 'Count']
                fig1 = px.pie(seller_share, values='Count', names='Seller_Type',
                             title='Market Share by Seller Type')
                fig1.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig1, use_container_width=True)
                
            with col2:
                # 3.2 Revenue by Seller Type
                revenue_by_seller = df.groupby('Seller_Type')['Revenue'].sum().sort_values(ascending=False).reset_index()
                revenue_by_seller.columns = ['Seller_Type', 'Revenue']
                revenue_by_seller['Revenue_Cr'] = revenue_by_seller['Revenue'] / 1e7
                fig2 = px.bar(revenue_by_seller, x='Seller_Type', y='Revenue_Cr',
                             title='Total Revenue by Seller Type (in Crores)',
                             color='Seller_Type',
                             labels={'Revenue_Cr': 'Revenue (in Crores)'})
                fig2.update_layout(showlegend=False)
                st.plotly_chart(fig2, use_container_width=True)
            
            col3, col4 = st.columns(2)
            
            with col3:
                # 3.3 Monthly Sales Trend
                monthly_sales = df.groupby(['Purchase_Year', 'Purchase_Month']).size().reset_index(name='Count')
                monthly_sales['Date'] = pd.to_datetime(monthly_sales['Purchase_Year'].astype(str) + '-' + monthly_sales['Purchase_Month'].astype(str))
                fig3 = px.line(monthly_sales, x='Date', y='Count',
                              title='Monthly Sales Trend',
                              markers=True)
                fig3.update_traces(line=dict(width=3))
                st.plotly_chart(fig3, use_container_width=True)
                
            with col4:
                # 3.4 Average Selling Price by Vehicle Category
                avg_price_category = df.groupby('Vehicle_Category')['Selling_Price'].mean().reset_index()
                avg_price_category.columns = ['Vehicle_Category', 'Average_Price']
                avg_price_category['Average_Price_Lakhs'] = avg_price_category['Average_Price'] / 1e5
                fig4 = px.bar(avg_price_category, x='Vehicle_Category', y='Average_Price_Lakhs',
                             title='Average Selling Price by Vehicle Category (in Lakhs)',
                             color='Vehicle_Category',
                             labels={'Average_Price_Lakhs': 'Average Price (in Lakhs)'})
                fig4.update_layout(showlegend=False)
                st.plotly_chart(fig4, use_container_width=True)

        plot_business_analysis()

    # Customer Segmentation Section
    elif selected_section == "Customer Segmentation":
        st.markdown('<h2 class="section-header">🎯 Customer Segmentation Analysis</h2>', unsafe_allow_html=True)
       
        st.info("Performing customer segmentation using K-means clustering...")
       
        # Prepare data for clustering
        def prepare_clustering_data():
            clustering_data = df[['Age', 'Annual_Income', 'Selling_Price', 'Units_Sold']].copy()
           
            categorical_features = ['Vehicle_Category', 'Fuel_Type', 'Income_Bracket', 'Occupation']
            for feature in categorical_features:
                dummies = pd.get_dummies(df[feature], prefix=feature)
                clustering_data = pd.concat([clustering_data, dummies], axis=1)
           
            return clustering_data

        clustering_data = prepare_clustering_data()

        # Standardize the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(clustering_data)

        # Elbow method
        st.subheader("Determining Optimal Number of Clusters")
       
        with st.spinner("Calculating optimal clusters..."):
            def find_optimal_clusters(data, max_k=10):
                wcss = []
                for i in range(1, max_k+1):
                    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
                    kmeans.fit(data)
                    wcss.append(kmeans.inertia_)
               
                # Convert range to list for Plotly
                k_values = list(range(1, max_k+1))
                
                # Create the elbow plot using a single trace with lines+markers
                fig = go.Figure()
                
                # Add main line with markers
                fig.add_trace(go.Scatter(
                    x=k_values,
                    y=wcss,
                    mode='lines+markers',
                    line=dict(width=3, color='blue'),
                    marker=dict(size=8, color='red'),
                    name='WCSS'
                ))
                
                fig.update_layout(
                    title='Elbow Method for Optimal Clusters',
                    xaxis_title='Number of Clusters',
                    yaxis_title='WCSS (Within-Cluster Sum of Squares)',
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
               
                return wcss

            wcss = find_optimal_clusters(scaled_data)
       
        # Apply K-means clustering
        optimal_clusters = st.slider("Select number of clusters", min_value=2, max_value=8, value=4)
       
        kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)
        df['Customer_Segment'] = kmeans.fit_predict(scaled_data)

        # Calculate silhouette score
        silhouette_avg = silhouette_score(scaled_data, df['Customer_Segment'])
        st.metric("Silhouette Score", f"{silhouette_avg:.3f}")

        # Segment analysis
        st.subheader("Customer Segment Profiles")
       
        def analyze_customer_segments():
            segment_profile = df.groupby('Customer_Segment').agg({
                'Age': 'mean',
                'Annual_Income': 'mean',
                'Selling_Price': 'mean',
                'Units_Sold': 'mean',
                'Vehicle_Category': lambda x: x.mode()[0],
                'Income_Bracket': lambda x: x.mode()[0],
                'Occupation': lambda x: x.mode()[0]
            }).round(2)
           
            segment_profile['Segment_Size'] = df['Customer_Segment'].value_counts().sort_index()
            segment_profile['Segment_Percentage'] = (segment_profile['Segment_Size'] / len(df) * 100).round(2)
           
            st.dataframe(segment_profile)
           
            return segment_profile

        segment_profile = analyze_customer_segments()

        # Visualize customer segments
        st.subheader("Customer Segment Visualization")
       
        def plot_customer_segments():
            col1, col2 = st.columns(2)
            
            with col1:
                # Segment size
                segment_sizes = df['Customer_Segment'].value_counts().sort_index().reset_index()
                segment_sizes.columns = ['Segment', 'Count']
                fig1 = px.pie(segment_sizes, values='Count', names='Segment',
                             title='Customer Segment Distribution')
                fig1.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig1, use_container_width=True)
                
            with col2:
                # Average income by segment
                income_by_segment = df.groupby('Customer_Segment')['Annual_Income'].mean().reset_index()
                income_by_segment.columns = ['Segment', 'Average_Income']
                income_by_segment['Average_Income_Lakhs'] = income_by_segment['Average_Income'] / 1e5
                fig2 = px.bar(income_by_segment, x='Segment', y='Average_Income_Lakhs',
                             title='Average Annual Income by Segment (in Lakhs)',
                             color='Segment',
                             labels={'Average_Income_Lakhs': 'Income (in Lakhs)'})
                fig2.update_layout(showlegend=False)
                st.plotly_chart(fig2, use_container_width=True)
            
            col3, col4 = st.columns(2)
            
            with col3:
                # Average age by segment
                age_by_segment = df.groupby('Customer_Segment')['Age'].mean().reset_index()
                age_by_segment.columns = ['Segment', 'Average_Age']
                fig3 = px.bar(age_by_segment, x='Segment', y='Average_Age',
                             title='Average Age by Segment',
                             color='Segment')
                fig3.update_layout(showlegend=False)
                st.plotly_chart(fig3, use_container_width=True)
                
            with col4:
                # Preferred vehicle category by segment
                vehicle_pref = pd.crosstab(df['Customer_Segment'], df['Vehicle_Category'], normalize='index').reset_index()
                vehicle_pref_melted = pd.melt(vehicle_pref, id_vars=['Customer_Segment'], 
                                             value_vars=vehicle_pref.columns[1:],
                                             var_name='Vehicle_Category', value_name='Proportion')
                fig4 = px.bar(vehicle_pref_melted, x='Customer_Segment', y='Proportion',
                             color='Vehicle_Category', barmode='stack',
                             title='Vehicle Category Preference by Segment')
                fig4.update_layout(xaxis_title='Customer Segment', yaxis_title='Proportion')
                st.plotly_chart(fig4, use_container_width=True)

        plot_customer_segments()

    # Business Intelligence Section
    elif selected_section == "Business Intelligence":
        st.markdown('<h2 class="section-header">📈 Business Intelligence Insights</h2>', unsafe_allow_html=True)
       
        st.subheader("Top Performing Models")
        top_models_revenue = df.groupby('Model_Name')['Revenue'].sum().sort_values(ascending=False).head(5)
       
        # Create bar chart for top models
        top_models_df = top_models_revenue.reset_index()
        top_models_df.columns = ['Model_Name', 'Revenue']
        top_models_df['Revenue_Cr'] = top_models_df['Revenue'] / 1e7
        
        fig = px.bar(top_models_df, x='Model_Name', y='Revenue_Cr',
                    title='Top 5 Models by Revenue (in Crores)',
                    color='Revenue_Cr',
                    labels={'Revenue_Cr': 'Revenue (in Crores)'})
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
       
        for i, (model, revenue) in enumerate(top_models_revenue.items(), 1):
            with st.expander(f"{i}. {model}: ₹{revenue/1e7:.2f} Crores"):
                model_data = df[df['Model_Name'] == model].iloc[0]
                avg_price = df[df['Model_Name'] == model]['Selling_Price'].mean()
                units_sold = df[df['Model_Name'] == model]['Units_Sold'].sum()
               
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Average Price", f"₹{avg_price:,.0f}")
                with col2:
                    st.metric("Units Sold", units_sold)
                with col3:
                    st.metric("Vehicle Type", model_data['Vehicle_Type'])
       
        st.subheader("City Performance")
        city_revenue = df.groupby('City')['Revenue'].sum().sort_values(ascending=False).head(5)
        
        # Create bar chart for top cities
        city_revenue_df = city_revenue.reset_index()
        city_revenue_df.columns = ['City', 'Revenue']
        city_revenue_df['Revenue_Cr'] = city_revenue_df['Revenue'] / 1e7
        
        fig = px.bar(city_revenue_df, x='City', y='Revenue_Cr',
                    title='Top 5 Cities by Revenue (in Crores)',
                    color='Revenue_Cr',
                    labels={'Revenue_Cr': 'Revenue (in Crores)'})
        st.plotly_chart(fig, use_container_width=True)
       
        for city, revenue in city_revenue.items():
            city_data = df[df['City'] == city]
            st.write(f"**{city}**: ₹{revenue/1e7:.2f} Crores")
            st.progress(min(revenue / city_revenue.max(), 1.0))

    # City Analysis Section
    elif selected_section == "City Analysis":
        st.markdown('<h2 class="section-header">🏙️ City-wise Analysis</h2>', unsafe_allow_html=True)
       
        cities = df['City'].unique()
        selected_city = st.selectbox("Select City", cities)
       
        if selected_city:
            city_data = df[df['City'] == selected_city]
           
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Revenue", f"₹{city_data['Revenue'].sum()/1e7:.2f} Cr")
            with col2:
                st.metric("Total Customers", len(city_data))
            with col3:
                st.metric("Average Transaction", f"₹{city_data['Selling_Price'].mean():,.0f}")
            with col4:
                st.metric("Market Share", f"{(len(city_data)/len(df)*100):.1f}%")
           
            # Vehicle type distribution
            st.subheader("Vehicle Type Distribution")
            vehicle_share = city_data['Vehicle_Type'].value_counts().reset_index()
            vehicle_share.columns = ['Vehicle_Type', 'Count']
            fig = px.pie(vehicle_share, values='Count', names='Vehicle_Type', 
                        title=f'Vehicle Type Distribution in {selected_city}')
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig, use_container_width=True)
           
            # Top models in city
            st.subheader("Top Models")
            top_city_models = city_data.groupby('Model_Name')['Revenue'].sum().sort_values(ascending=False).head(5).reset_index()
            top_city_models.columns = ['Model_Name', 'Revenue']
            top_city_models['Revenue_Cr'] = top_city_models['Revenue'] / 1e7
            
            fig = px.bar(top_city_models, x='Model_Name', y='Revenue_Cr',
                        title=f'Top 5 Models in {selected_city} by Revenue (in Crores)',
                        color='Revenue_Cr',
                        labels={'Revenue_Cr': 'Revenue (in Crores)'})
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

    # Revenue Prediction Section
    elif selected_section == "Revenue Prediction":
        st.markdown('<h2 class="section-header">🔮 Revenue Prediction Model</h2>', unsafe_allow_html=True)
       
        with st.spinner("Training prediction model..."):
            def revenue_prediction_analysis():
                # Prepare data for prediction
                prediction_data = df.copy()
               
                # Select features and target
                features = ['Age', 'Annual_Income', 'Units_Sold', 'Vehicle_Category', 'Fuel_Type',
                            'Transmission', 'Income_Bracket', 'Occupation', 'Seller_Type']
               
                # Create dummy variables
                X = pd.get_dummies(prediction_data[features], drop_first=True)
                y = prediction_data['Revenue']
               
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
               
                # Train model
                rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
                rf_model.fit(X_train, y_train)
               
                # Predictions
                y_pred = rf_model.predict(X_test)
               
                # Evaluation
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
               
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Mean Absolute Error", f"₹{mae:,.0f}")
                with col2:
                    st.metric("R² Score", f"{r2:.3f}")
               
                # Feature importance
                feature_importance = pd.DataFrame({
                    'feature': X.columns,
                    'importance': rf_model.feature_importances_
                }).sort_values('importance', ascending=False).head(10)
               
                st.subheader("Top 10 Features Influencing Revenue")
                fig = px.bar(feature_importance, x='importance', y='feature',
                            title='Feature Importance',
                            orientation='h',
                            labels={'importance': 'Importance Score', 'feature': 'Feature'})
                fig.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig, use_container_width=True)
               
                return rf_model, feature_importance

            rf_model, feature_importance = revenue_prediction_analysis()

    # Comprehensive Dashboard Section
    elif selected_section == "Comprehensive Dashboard":
        st.markdown('<h2 class="section-header">📋 Comprehensive Business Dashboard</h2>', unsafe_allow_html=True)
       
        # Key Metrics
        st.subheader("Key Business Metrics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Revenue", f"₹{df['Revenue'].sum()/1e7:.2f} Cr")
        with col2:
            st.metric("Total Customers", len(df))
        with col3:
            st.metric("Avg Transaction", f"₹{df['Selling_Price'].mean():,.0f}")
        with col4:
            st.metric("Most Popular Vehicle", df['Vehicle_Type'].mode()[0])
       
        # Quick insights
        st.subheader("Market Insights")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Top 3 Models by Revenue:**")
            top_models = df.groupby('Model_Name')['Revenue'].sum().sort_values(ascending=False).head(3)
            for model, revenue in top_models.items():
                st.write(f"- {model}: ₹{revenue/1e7:.2f} Cr")
       
        with col2:
            st.write("**Top 3 Cities by Revenue:**")
            top_cities = df.groupby('City')['Revenue'].sum().sort_values(ascending=False).head(3)
            for city, revenue in top_cities.items():
                st.write(f"- {city}: ₹{revenue/1e7:.2f} Cr")
       
        # Recent trends
        st.subheader("Recent Sales Trend")
        monthly_trend = df.groupby(['Purchase_Year', 'Purchase_Month']).size().reset_index(name='Count')
        monthly_trend['Date'] = pd.to_datetime(monthly_trend['Purchase_Year'].astype(str) + '-' + monthly_trend['Purchase_Month'].astype(str))
       
        fig = px.line(monthly_trend, x='Date', y='Count', 
                     title='Monthly Sales Trend',
                     markers=True)
        fig.update_traces(line=dict(width=3))
        st.plotly_chart(fig, use_container_width=True)

    # Footer
    st.markdown("---")
    st.markdown("### 🚗 Automobile Market Analysis Dashboard")
    st.markdown("*Comprehensive market analysis and business intelligence platform*")

if __name__ == "__main__":
    main()