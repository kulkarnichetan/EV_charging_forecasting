import requests

# 🔑 API Key from IBM Cloud
API_KEY = "pu0yHWSFEd94csg9CaBJ-qphpsUfaPv0AeYVYpCjHDDp"

# 🔒 Get access token
token_response = requests.post(
    'https://iam.cloud.ibm.com/identity/token',
    data={"apikey": API_KEY, "grant_type": 'urn:ibm:params:oauth:grant-type:apikey'}
)
mltoken = token_response.json()["access_token"]

# ✅ Headers for request
headers = {
    'Content-Type': 'application/json',
    'Authorization': 'Bearer ' + mltoken
}

# 🧠 Your user input here (message to AI agent)
payload = {
    "messages": [
        {
            "role": "user",
            "content": "How can I reduce plastic use at home?"
        }
    ]
}

# 🌐 Watsonx Assistant deployment endpoint (replace if yours is different)
url = "https://us-south.ml.cloud.ibm.com/ml/v4/deployments/ad5f3f05-217b-46ee-862b-b37b20ee85b0/ai_service_stream?version=2021-05-01"

# 🚀 Make the API request
response = requests.post(url, headers=headers, json=payload)

# 🧾 Print the response
print("Scoring response:")
try:
    print(response.json())
except ValueError:
    print(response.text)
