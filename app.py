import streamlit as st
from recommender import MovieRecommender

@st.cache_resource
def load_recommender():
    return MovieRecommender()

recommender = load_recommender()

st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 Advanced Movie Recommendation System")
st.markdown("Hybrid system: Collaborative Filtering (SVD) + Content-Based (Genres & Tags)")

col1, col2 = st.columns(2)
with col1:
    user_id = st.number_input("User ID (1-943)", min_value=1, max_value=943, value=1, step=1)
with col2:
    movie_query = st.text_input("Search for a movie you like", placeholder="Type a movie title...")

if movie_query:
    search_results = recommender.search_movies(movie_query)
    if not search_results:
        st.warning("No matching movies found.")
    else:
        movie_options = [f"{title} (ID: {mid})" for mid, title in search_results]
        selected = st.selectbox("Select the exact movie", movie_options)
        selected_movie_id = int(selected.split("ID: ")[1][:-1])

        if st.button("Get Recommendations"):
            selected_title = recommender.get_movie_title(selected_movie_id)
            st.subheader(f"Because you liked: {selected_title}")

            hybrid_recs = recommender.hybrid_recommend(user_id, selected_movie_id, n=10, collab_weight=0.5)

            if not hybrid_recs:
                st.info("Not enough data for recommendations. Try another movie or user.")
            else:
                st.subheader("🎯 Hybrid Recommendations (for you)")
                cols = st.columns(5)
                for i, (mid, title) in enumerate(hybrid_recs[:10]):
                    with cols[i % 5]:
                        st.markdown(f"**{title}**")
                        st.caption(f"Movie ID: {mid}")

                st.subheader("📚 More Content-Based Similar Movies")
                content_recs = recommender.content_based_top_n(selected_movie_id, n=20)
                filtered = [(mid, title) for mid, title in content_recs if (mid, title) not in hybrid_recs]
                cols2 = st.columns(5)
                for i, (mid, title) in enumerate(filtered[:10]):
                    with cols2[i % 5]:
                        st.markdown(f"**{title}**")
                        st.caption(f"Movie ID: {mid}")
else:
    st.info("👆 Enter a movie title to start")
