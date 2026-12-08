**Netflix Shows & Movies**

**Aim**

To analyze Netflix dataset and compare movies vs TV shows, top producing countries, and release year trends.

**Procedure / Algorithm**

  1)Load dataset (netflix_titles.csv).
  2)Count movies vs TV shows.
  3)Group by country → top contributors.
  4)Create pivot table (release year vs type).
  5)Visualize with bar & line charts.

**Program**
```
import pandas as pd
import numpy as np

url = "https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv"

df = pd.read_csv(url)

print("Dataset Loaded Successfully")
# First 5 rows
print(df.head())

# Last 5 rows
print(df.tail())

# Shape of dataset
print("Shape:", df.shape)

# Column names
print("Columns:", df.columns)

# Data types
print(df.dtypes)

# Dataset information
df.info()

# Statistical summary
print(df.describe())
# Identify missing values
print(df.isnull().sum())

# Calculate missing value percentages
print((df.isnull().sum() / len(df)) * 100)

# Fill missing values
df['director'] = df['director'].fillna("Unknown")
df['country'] = df['country'].fillna("Unknown")
df['cast'] = df['cast'].fillna("Unknown")
df['rating'] = df['rating'].fillna(df['rating'].mode()[0])

# Display missing values after filling
print(df.isnull().sum())

# Create another DataFrame by dropping missing director and country
df_dropped = pd.read_csv(url)

df_dropped = df_dropped.dropna(subset=['director', 'country'])

print(df_dropped.head())
# Display selected columns
print(df[['title', 'country', 'release_year']])

# Retrieve rows from index 100 to 120
print(df.iloc[100:121])

# Label-based indexing using loc
print(df.loc[100:120, ['title', 'country', 'release_year']])

# Position-based indexing using iloc
print(df.iloc[100:121, [2, 5, 7]])
# Create Movie Age column
df['Movie Age'] = 2026 - df['release_year']

# Create Is Recent Content column
df['Is Recent Content'] = df['release_year'] >= 2020

# Display new columns
print(df[['title', 'release_year', 'Movie Age', 'Is Recent Content']])

# Average Movie Age
print("Average Movie Age:", df['Movie Age'].mean())

# Oldest content
print("Oldest Content:")
print(df.loc[df['release_year'].idxmin()])

# Newest content
print("Newest Content:")
print(df.loc[df['release_year'].idxmax()])
# Sort in ascending order
print(df.sort_values(by='release_year', ascending=True))

# Sort in descending order
print(df.sort_values(by='release_year', ascending=False))

# Top 10 recently released titles
print(df.nlargest(10, 'release_year')[['title', 'release_year']])

# Top 10 oldest titles
print(df.nsmallest(10, 'release_year')[['title', 'release_year']])
# Identify duplicate records
print(df.duplicated())

# Count duplicate rows
print("Duplicate Count:", df.duplicated().sum())

# Remove duplicate records
df_unique = df.drop_duplicates()

# Display updated DataFrame
print(df_unique)

# Check duplicates after removal
print("Duplicates after removal:", df_unique.duplicated().sum())
# Separate Movies and TV Shows
movies = df[df['type'] == 'Movie']
tv_shows = df[df['type'] == 'TV Show']

# Concatenate Movies and TV Shows
combined = pd.concat([movies, tv_shows])

print(combined)

# Create Title and Director DataFrame
title_director = df[['title', 'director']]

# Create Title and Country DataFrame
title_country = df[['title', 'country']]

# Merge using title
merged = pd.merge(title_director, title_country, on='title')

print(merged.head())
# Minimum release year
print("Minimum:", df['release_year'].min())

# Maximum release year
print("Maximum:", df['release_year'].max())

# Mean
print("Mean:", df['release_year'].mean())

# Median
print("Median:", df['release_year'].median())

# Standard deviation
print("Standard Deviation:", df['release_year'].std())

# Distribution based on release year
print(df['release_year'].value_counts())
# Remove missing cast values
cast_df = df[df['cast'] != 'Unknown'].copy()

# Split cast names
cast_df['cast'] = cast_df['cast'].str.split(',')

# Separate individual actors into rows
cast_df = cast_df.explode('cast')

# Remove extra spaces
cast_df['cast'] = cast_df['cast'].str.strip()

# Count titles for each actor
actor_count = cast_df.groupby('cast')['title'].count()

# Sort in descending order
actor_count = actor_count.sort_values(ascending=False)

# Display top 10 actors
print(actor_count.head(10))
# Separate Movies and TV Shows
movies = df[df['type'] == 'Movie'].copy()
tv_shows = df[df['type'] == 'TV Show'].copy()

# Extract movie runtime
movies['runtime'] = movies['duration'].str.extract(r'(\d+)').astype(float)

# Extract number of seasons
tv_shows['seasons'] = tv_shows['duration'].str.extract(r'(\d+)').astype(float)

# Movie runtime descriptive statistics
print(movies['runtime'].describe())

# Mean, median, minimum and maximum
print("Mean:", movies['runtime'].mean())
print("Median:", movies['runtime'].median())
print("Minimum:", movies['runtime'].min())
print("Maximum:", movies['runtime'].max())

# TV Show season analysis
print(tv_shows['seasons'].describe())

# Count TV Shows based on seasons
print(tv_shows.groupby('seasons')['title'].count())

# Calculate Q1 and Q3
Q1 = movies['runtime'].quantile(0.25)
Q3 = movies['runtime'].quantile(0.75)

# Calculate IQR
IQR = Q3 - Q1

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

# Identify outliers
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = movies[
    (movies['runtime'] < lower) |
    (movies['runtime'] > upper)
]

print("Outliers:")
print(outliers[['title', 'runtime']])

# Create pivot table
pivot = pd.pivot_table(
    df,
    index='type',
    columns='rating',
    values='title',
    aggfunc='count',
    fill_value=0
)

print(pivot)
# Remove missing and Unknown country values
country_df = df[df['country'] != 'Unknown'].copy()

# Split country names
country_df['country'] = country_df['country'].str.split(',')

# Separate countries into individual rows
country_df = country_df.explode('country')

# Remove extra spaces
country_df['country'] = country_df['country'].str.strip()

# Count titles by country
country_count = country_df.groupby('country')['title'].count()

# Top 10 countries
print(country_count.sort_values(ascending=False).head(10))


# Genre Analysis

# Remove missing genre values
genre_df = df[df['listed_in'].notnull()].copy()

# Split genres
genre_df['listed_in'] = genre_df['listed_in'].str.split(',')

# Separate genres into individual rows
genre_df = genre_df.explode('listed_in')

# Remove extra spaces
genre_df['listed_in'] = genre_df['listed_in'].str.strip()

# Count genres
genre_count = genre_df.groupby('listed_in')['title'].count()

# Top 10 genres
print(genre_count.sort_values(ascending=False).head(10))


# Pivot Table: Movies vs TV Shows across genres
genre_pivot = pd.pivot_table(
    genre_df,
    index='listed_in',
    columns='type',
    values='title',
    aggfunc='count',
    fill_value=0
)

print(genre_pivot)
# Create a copy of dataset
multi_df = df.copy()

# Remove missing and Unknown country values
multi_df = multi_df[multi_df['country'] != 'Unknown'].copy()

# Split country names
multi_df['country'] = multi_df['country'].str.split(',')

# Separate countries into individual rows
multi_df = multi_df.explode('country')

# Remove extra spaces
multi_df['country'] = multi_df['country'].str.strip()


# Create MultiIndex using Country and Type
multi_index = multi_df.set_index(['country', 'type'])

print(multi_index)


# Analyze rating distribution across Movies and TV Shows
rating_group = multi_df.groupby(['type', 'rating'])['title'].count()

print(rating_group)


# Compare content types across rating categories
rating_pivot = pd.pivot_table(
    multi_df,
    index='rating',
    columns='type',
    values='title',
    aggfunc='count',
    fill_value=0
)

print(rating_pivot)


# Summarize titles by country, type and rating
country_rating_pivot = pd.pivot_table(
    multi_df,
    index='country',
    columns=['type', 'rating'],
    values='title',
    aggfunc='count',
    fill_value=0
)

print(country_rating_pivot)


# Release year-wise content distribution
year_pivot = pd.pivot_table(
    multi_df,
    index='release_year',
    columns='type',
    values='title',
    aggfunc='count',
    fill_value=0
)

print(year_pivot)


# Use unstack to reshape grouped data
year_group = multi_df.groupby(
    ['release_year', 'type']
)['title'].count()

year_unstack = year_group.unstack(fill_value=0)

print(year_unstack)


# Access a specific country and content type using loc
print(multi_index.loc[('India', 'Movie')])
```

**Ouptut**
<img width="563" height="661" alt="image" src="https://github.com/user-attachments/assets/52037999-5804-4cc3-81fd-86ded2f4b0b4" />
<img width="572" height="630" alt="image" src="https://github.com/user-attachments/assets/4a0d6cf0-c02d-488b-966c-d9f428861e92" />
<img width="530" height="565" alt="image" src="https://github.com/user-attachments/assets/8a752daa-4e14-4b1d-9dc5-f9c50b3624ae" />
<img width="532" height="367" alt="image" src="https://github.com/user-attachments/assets/bca76df8-d1e1-446e-a9cc-6f4f0f1a4cf5" />
<img width="575" height="780" alt="image" src="https://github.com/user-attachments/assets/1ecebe30-72a6-411f-a9bc-51e962ef8012" />
<img width="503" height="732" alt="image" src="https://github.com/user-attachments/assets/de1c8213-6a2f-4ef9-8c51-9a5031527b77" />
<img width="543" height="707" alt="image" src="https://github.com/user-attachments/assets/93307419-63c2-44d2-9cac-d02c4fdfec39" />
<img width="483" height="487" alt="image" src="https://github.com/user-attachments/assets/4c6318f8-3c6c-4e5f-b9a1-9c7e8042dd52" />
<img width="510" height="657" alt="image" src="https://github.com/user-attachments/assets/5eb76cc2-ac4f-4742-87df-dbb644bd78fb" />
<img width="452" height="843" alt="image" src="https://github.com/user-attachments/assets/7c637f43-e2df-4170-8b4e-a3f111e04b88" />
<img width="507" height="532" alt="image" src="https://github.com/user-attachments/assets/f1469961-206c-47fb-8a5f-d75382864bb3" />
<img width="486" height="832" alt="image" src="https://github.com/user-attachments/assets/7199affe-b811-466c-9432-c0a34306f2ef" />
<img width="472" height="448" alt="image" src="https://github.com/user-attachments/assets/ddeccc85-687f-4e85-bd57-ed8aa0b5d531" />
<img width="422" height="835" alt="image" src="https://github.com/user-attachments/assets/825536a2-d2bf-4afc-a934-f6d991c728e4" />
<img width="476" height="446" alt="image" src="https://github.com/user-attachments/assets/7dcba465-b887-4da9-9843-35dd16f71195" />
<img width="337" height="191" alt="image" src="https://github.com/user-attachments/assets/425f1146-2476-4867-b164-117391eddc64" />
<img width="237" height="138" alt="Screenshot 2026-12-08 091344" src="https://github.com/user-attachments/assets/a5b463cd-fc01-46a4-820c-518fd055b3ca" />
<img width="475" height="716" alt="image" src="https://github.com/user-attachments/assets/66d102f6-a9ab-4980-95dd-578f5c6fe9b1" />
<img width="362" height="736" alt="Screenshot 2026-12-08 091445" src="https://github.com/user-attachments/assets/70fee81d-db6c-4dd8-9b54-c6385eafbb16" />
<img width="493" height="751" alt="image" src="https://github.com/user-attachments/assets/3ad0d043-5738-4021-86cb-9a5c7a36d49a" />
<img width="540" height="792" alt="image" src="https://github.com/user-attachments/assets/f73f49d8-e397-43b0-be37-4e80839a8b16" />
<img width="445" height="755" alt="image" src="https://github.com/user-attachments/assets/1868a004-75de-4fbd-9ba0-2cc2d8f32b51" />
<img width="475" height="747" alt="image" src="https://github.com/user-attachments/assets/935bb41d-cb68-495c-b7b9-b39b7d02baad" />
<img width="451" height="172" alt="image" src="https://github.com/user-attachments/assets/bd6d58b5-1ba9-4711-948c-cf243864191a" />

**Result**
Helps Netflix in content planning & investments.
