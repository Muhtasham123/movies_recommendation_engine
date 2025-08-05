import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

df = pd.read_csv("movies.csv")

df['genres_list'] = df['genres'].fillna('').str.split('|')

mlb = MultiLabelBinarizer()

genre_matrix = mlb.fit_transform(df['genres_list'])
titles_list = np.array(df["title"])

K = 10
def calc_distance(new_X,X,K,titles_list):
    
    distance_vector = np.linalg.norm(X - new_X,axis=1)

    sorted_indices = np.argsort(distance_vector.astype(float))
    sorted_titles = titles_list[sorted_indices]
    return sorted_titles[0:K]


print(df)
index = int(input("Enter sr no of movie you want to watch : "))
movie_genres = df.iloc[index]['genres_list']
encoded_list = mlb.transform([movie_genres])[0]
print("Recommended movies : ")
print(calc_distance(encoded_list,genre_matrix,K,titles_list))
