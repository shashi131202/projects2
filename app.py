import requests
from textblob import TextBlob

def get_x_posts(username, bearer_token):
    """Fetch recent tweets from X (Twitter)"""
    url = f"https://api.twitter.com/2/tweets/search/recent?query=from:{username}&tweet.fields=text"
    headers = {"Authorization": f"Bearer {bearer_token}"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return [tweet['text'] for tweet in response.json().get('data', [])]
    return []

def get_x_comments(tweet_id, bearer_token):
    """Fetch comments (replies) on a tweet"""
    url = f"https://api.twitter.com/2/tweets/{tweet_id}/replies?tweet.fields=text"
    headers = {"Authorization": f"Bearer {bearer_token}"}
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return [reply['text'] for reply in response.json().get('data', [])]
    return []

def get_instagram_posts(user_id, access_token):
    """Fetch recent Instagram posts"""
    url = f"https://graph.facebook.com/v18.0/{user_id}/media?fields=id,caption&access_token={access_token}"
    response = requests.get(url)
    if response.status_code == 200:
        return [(post['id'], post['caption']) for post in response.json().get('data', []) if 'caption' in post]
    return []

def get_instagram_comments(media_id, access_token):
    """Fetch comments on an Instagram post"""
    url = f"https://graph.facebook.com/v18.0/{media_id}/comments?fields=text&access_token={access_token}"
    response = requests.get(url)
    if response.status_code == 200:
        return [comment['text'] for comment in response.json().get('data', [])]
    return []

def analyze_sentiment(texts):
    """Perform sentiment analysis on a list of texts"""
    sentiments = {}
    for text in texts:
        sentiment = TextBlob(text).sentiment.polarity
        sentiments[text] = "Positive" if sentiment > 0 else "Negative" if sentiment < 0 else "Neutral"
    return sentiments

def main():
    X_BEARER_TOKEN = "AAAAAAAAAAAAAAAAAAAAAMCazQEAAAAAsFA71rFnLVrn5ykDXt0C%2BFQmRL0%3D8wK0n0UJjOwPL754M6DFFBBZlxnfsFdyBty0Gf2RSy2vHpQDN3"
    INSTAGRAM_ACCESS_TOKEN = "IGAAT6QzWDTAVBZAE5YNU9ycEhrVE9YN1JwTnUwc0VwYW9vSUVubGlldmRDd000bTAtcGxmQy15aGNlWmJobEFrWk9jX3JLQkRXMlFtMVhxcjktazgyY1VSaVNGblNoYjV0bUlSSW00Nks3UEVGekdoNnpmSWxESXhaeFFwNHdLUQZDZD"
    INSTAGRAM_USER_ID = "1129858668459511"  # Get this from the Instagram API
    X_USERNAME = "@Shashi111111"

    x_posts = get_x_posts(X_USERNAME, X_BEARER_TOKEN)
    insta_posts = get_instagram_posts(INSTAGRAM_USER_ID, INSTAGRAM_ACCESS_TOKEN)
    
    print("\nX Sentiment Analysis:")
    print(analyze_sentiment(x_posts))
    
    print("\nInstagram Sentiment Analysis:")
    insta_post_texts = [caption for _, caption in insta_posts]
    print(analyze_sentiment(insta_post_texts))
    
    print("\nX Comments Sentiment Analysis:")
    x_comments = []
    for post in x_posts:
        x_comments.extend(get_x_comments(post, X_BEARER_TOKEN))
    print(analyze_sentiment(x_comments))
    
    print("\nInstagram Comments Sentiment Analysis:")
    insta_comments = []
    for media_id, _ in insta_posts:
        insta_comments.extend(get_instagram_comments(media_id, INSTAGRAM_ACCESS_TOKEN))
    print(analyze_sentiment(insta_comments))

if __name__ == "__main__":
    main()
