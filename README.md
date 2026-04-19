# TechKart - E-Commerce Platform with K-Means Clustering Recommendation System

A full-featured Django-based e-commerce web application for tech products, featuring **K-Means clustering-based product recommendations**, secure authentication, cart management, and order processing.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Django](https://img.shields.io/badge/Django-5.x-green)
![scikit--learn](https://img.shields.io/badge/scikit--learn-K--Means-orange)

---

## Table of Contents

- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Algorithms in Detail](#algorithms-in-detail)
  - [1. K-Means Clustering Recommendation Engine](#1-k-means-clustering-recommendation-engine)
  - [2. Search Algorithm (Multi-Field OR Query)](#2-search-algorithm-multi-field-or-query)
  - [3. Cart Management (Upsert Pattern)](#3-cart-management-upsert-pattern)
  - [4. Price Snapshot Algorithm](#4-price-snapshot-algorithm)
  - [5. Authentication & Security](#5-authentication--security)
- [Database Models](#database-models)
- [API Endpoints](#api-endpoints)

---

## Features

- **Product Catalog** with categories, tags, search, and filtering
- **K-Means Clustering Recommendations** — groups similar products into clusters using ML
- **Shopping Cart** with add, update quantity, and remove operations
- **Dual Checkout** — cart checkout and "Buy Now" direct purchase
- **Order Management** with status tracking (pending, confirmed, delivered, cancelled)
- **User Authentication** — register, login, logout with role-based access
- **Admin Panel** — custom Django admin for product/order management
- **Responsive UI** with product detail pages and order history

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.12, Django 5.x |
| ML | scikit-learn (K-Means, TF-IDF), NumPy, SciPy |
| Database | SQLite (development) |
| Frontend | Django Templates, HTML/CSS |
| Auth | Django built-in auth (PBKDF2 + SHA256) |

---

## Project Structure

```
techkart/
├── manage.py
├── techkart/              # Project settings
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── store/                 # Main application
│   ├── models.py          # 7 data models
│   ├── views.py           # 16 class-based views
│   ├── recommendation.py  # K-Means recommendation engine
│   ├── urls.py            # URL routing
│   ├── admin.py           # Admin configuration
│   └── templates/store/   # HTML templates
└── requirements.txt
```

---

## Setup & Installation

```bash
# Clone the repository
git clone https://github.com/aljesh555/TechKart-Ecommerce.git
cd TechKart-Ecommerce

# Create virtual environment
python -m venv myenv
source myenv/bin/activate  # Linux/Mac
# myenv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Run migrations
python manage.py migrate

# Seed sample data (if available)
python manage.py seed_products

# Start server
python manage.py runserver
```

---

## Algorithms in Detail

### 1. K-Means Clustering Recommendation Engine

**File:** `store/recommendation.py` — `get_recommendations()`

This is the **core recommendation algorithm** used on product detail pages. It uses **K-Means Clustering** — an unsupervised machine learning algorithm — to group products into clusters based on their features, then recommends products from the same cluster.

#### What is K-Means Clustering?

K-Means is an unsupervised ML algorithm that partitions data into **K groups (clusters)** where each data point belongs to the cluster with the nearest centroid (center point).

```
Algorithm:
1. Choose K (number of clusters)
2. Randomly initialize K centroids
3. REPEAT until convergence:
   a. ASSIGN each data point to nearest centroid (Euclidean distance)
   b. UPDATE each centroid = mean of all points assigned to it
4. Return cluster assignments
```

#### Feature Engineering (How Products Become Vectors)

Each product is converted into a **numerical feature vector** using three types of features:

| Feature | Method | Purpose |
|---------|--------|---------|
| **Price** | Min-Max Normalization | Groups products with similar price ranges |
| **Category** | One-Hot Encoding | Groups products from the same category |
| **Tags** | TF-IDF Vectorization | Groups products with similar keywords/attributes |

##### Feature 1: Price (Min-Max Normalization)

```
normalized_price = (price - min_price) / (max_price - min_price)

Example:
  Prices: [999, 15999, 29999, 49999, 89999]
  min = 999, max = 89999, range = 89000
  
  ₹15,999 → (15999 - 999) / 89000 = 0.169
  ₹49,999 → (49999 - 999) / 89000 = 0.551
  ₹89,999 → (89999 - 999) / 89000 = 1.000
```

**Why normalize?** Without normalization, price (which can range from 100 to 100,000) would dominate over other features. Min-Max scaling brings all values to [0, 1].

##### Feature 2: Category (One-Hot Encoding)

```
Categories: [Smartphones, Laptops, Audio, Accessories]

Smartphone product → [1, 0, 0, 0]
Laptop product     → [0, 1, 0, 0]
Audio product      → [0, 0, 1, 0]
Accessory product  → [0, 0, 0, 1]
```

**Why one-hot?** Categories are nominal (no ordering). One-hot encoding prevents the algorithm from assuming "Laptops > Smartphones" numerically.

##### Feature 3: Tags (TF-IDF Vectorization)

**TF-IDF (Term Frequency - Inverse Document Frequency)** converts text tags into weighted numerical vectors.

```
TF(word, document)  = count(word in document) / total_words_in_document
IDF(word, all_docs) = log(total_documents / documents_containing_word)
TF-IDF = TF × IDF

Example:
  Product 1 tags: "bluetooth, wireless, noise-cancelling"
  Product 2 tags: "bluetooth, wired, studio"
  Product 3 tags: "5g, smartphone, wireless"
  
  "bluetooth" appears in 2/3 docs → IDF = log(3/2) = 0.405
  "noise-cancelling" appears in 1/3 docs → IDF = log(3/1) = 1.099
  
  → "noise-cancelling" gets HIGHER weight (more distinctive)
  → "bluetooth" gets LOWER weight (more common)
```

**Why TF-IDF?** It emphasizes **rare, distinctive** tags over common ones. A tag like "OLED" is more informative than "electronics".

#### Combined Feature Vector

All three features are **concatenated** into a single vector per product:

```
Product Vector = [price_normalized | category_one_hot | tag_tfidf_vector]
                  ↑ 1 value         ↑ N values         ↑ M values

Example (simplified):
  Samsung Galaxy S24 = [0.55 | 1,0,0,0 | 0.3,0.0,0.8,0.4,0.0,...]
  OnePlus 12         = [0.48 | 1,0,0,0 | 0.3,0.0,0.7,0.5,0.0,...]
  Sony WH-1000XM5    = [0.33 | 0,0,1,0 | 0.0,0.9,0.0,0.0,0.6,...]
```

#### Choosing K (Number of Clusters)

```python
k = max(2, min(total_products // 3, 8))
```

| Total Products | K | Reasoning |
|---------------|---|-----------|
| 6 | 2 | Minimum 2 clusters |
| 12 | 4 | 12 / 3 = 4 |
| 21 | 7 | 21 / 3 = 7 |
| 30+ | 8 | Capped at 8 to avoid over-segmentation |

#### How Recommendations are Generated

```
function get_recommendations(product, count=4):

    # STEP 1: Feature Engineering
    for each product in catalog:
        price_feature    = MinMaxScale(product.price)        # [0, 1]
        category_feature = OneHotEncode(product.category)    # [0,0,1,0,...]
        tag_feature      = TF-IDF(product.tags)              # [0.3,0.8,...]
        
        feature_vector = concatenate(price, category, tags)
    
    # STEP 2: K-Means Clustering
    k = max(2, min(n_products / 3, 8))
    kmeans = KMeans(n_clusters=k)
    cluster_labels = kmeans.fit_predict(all_feature_vectors)
    
    # STEP 3: Find Same-Cluster Products
    source_cluster = cluster_labels[current_product]
    candidates = products where cluster == source_cluster
    
    # STEP 4: Rank by Euclidean Distance Within Cluster
    for each candidate in same cluster:
        distance = ||source_vector - candidate_vector||₂
        # Euclidean distance: sqrt(Σ(aᵢ - bᵢ)²)
    
    # STEP 5: Fallback — If Not Enough in Cluster
    if |candidates| < count:
        add products from OTHER clusters (sorted by distance)
    
    # STEP 6: Convert Distance to Similarity Score
    similarity = max(0, 100 × (1 - distance / (max_distance × 1.5)))
    
    sort by distance ascending (closest = most similar)
    return top `count` products with similarity scores
```

#### Visual Example

```
Cluster Visualization (simplified 2D):

    Price ↑
     high │         ● Laptop A
          │       ● Laptop B     ← Cluster 2 (Laptops)
          │         ● Laptop C
          │
     mid  │  ★ Phone A                    
          │    ● Phone B          ← Cluster 1 (Phones)  ★ = current product
          │  ● Phone C
          │
     low  │              ● Earbuds A
          │            ● Earbuds B    ← Cluster 3 (Audio)
          │              ● Earbuds C
          └──────────────────────────→ Tags

    Viewing "Phone A" (★):
    Recommendations = Phone B (closest), Phone C (next closest)
    from Cluster 1, ranked by Euclidean distance to ★
```

#### Actual Test Results

```
Input: Samsung Galaxy S24
Recommendations:
  1. OnePlus 12         → 67% match (same cluster — phones)
  2. Apple iPhone 15    → 58% match (same cluster — phones)
  3. Google Pixel 8     → 56% match (same cluster — phones)
  4. Samsung Galaxy Watch 6 → 33% match (nearest from other cluster)
```

---

### 2. Search Algorithm (Multi-Field OR Query)

**File:** `store/views.py` — `ProductListView`

#### How It Works

Uses Django's `Q` objects to perform **case-insensitive substring search** across multiple fields simultaneously.

```
function search(query):
    results = Product.filter(
        name__icontains(query)        OR
        description__icontains(query) OR
        tags__icontains(query)
    )
    return results
```

#### Algorithm Properties

| Property | Value |
|----------|-------|
| Search Type | Case-insensitive substring matching (`LIKE '%query%'` in SQL) |
| Fields Searched | name, description, tags |
| Combination | OR (matches any field) |
| Ranking | No ranking — returns all matches in DB order |

#### SQL Equivalent

```sql
SELECT * FROM store_product 
WHERE LOWER(name) LIKE LOWER('%query%')
   OR LOWER(description) LIKE LOWER('%query%')
   OR LOWER(tags) LIKE LOWER('%query%');
```

---

### 3. Cart Management (Upsert Pattern)

**File:** `store/views.py` — `AddToCartView`, `UpdateCartView`

#### Add to Cart Algorithm (Atomic Upsert)

```
function add_to_cart(user, product):
    cart = get_or_create Cart for user       # atomic operation
    item, is_new = get_or_create CartItem(cart, product)
    
    if is_new:
        item.quantity = 1   # default
    else:
        item.quantity += 1  # increment existing
        item.save()
```

**Why `get_or_create`?** It's an atomic database operation — prevents race conditions where two concurrent requests could create duplicate cart items.

#### Update Cart Algorithm (Three-Action State Machine)

```
function update_cart(item, action):
    switch action:
        case 'increase':
            item.quantity += 1
            
        case 'decrease':
            if item.quantity > 1:
                item.quantity -= 1
            else:
                DELETE item    # auto-remove at zero
                
        case 'remove':
            DELETE item        # immediate removal
```

#### Cart Total Calculation

```
Cart.total = Σ (item.product.price × item.quantity) for all items in cart
```

Computed in Python via generator expression — recalculated on every request (no cached/stale totals).

---

### 4. Price Snapshot Algorithm

**File:** `store/views.py` — `CheckoutView`

A critical e-commerce integrity pattern that **freezes prices at the moment of purchase**.

```
function checkout(cart, shipping_info):
    order = create Order(total = cart.get_total())
    
    for each item in cart:
        create OrderItem(
            product  = item.product,
            quantity = item.quantity,
            price    = item.product.price    # SNAPSHOT: frozen at purchase time
        )
    
    clear cart
    return order
```

**Why Price Snapshots Matter:**
- Product prices can change after purchase
- Without snapshots, historical order totals would change retroactively
- Ensures **financial integrity** — what customer paid is permanently recorded
- Industry standard for all e-commerce systems

---

### 5. Authentication & Security

**File:** `store/views.py` — `RegisterView`, `LoginView`

#### Registration Algorithm

```
function register(username, email, password):
    if User.exists(username):
        return error("Username already taken")
    
    user = User.create(
        username = username,
        email    = email,
        password = PBKDF2_SHA256(password)   # Django auto-hashes
    )
    redirect to login
```

#### Login Algorithm with Role-Based Access

```
function login(username, password):
    user = authenticate(username, password)
    # Django internally: hash(input_password) == stored_hash
    
    if user is None:
        return error("Invalid credentials")
        # Note: same message for wrong username OR password (security best practice)
    
    if user.is_staff:
        return error("Admins must use admin panel")
        # Staff are blocked from customer-facing login
    
    create session(user)
    redirect to home
```

#### Security Features

| Feature | Implementation |
|---------|---------------|
| Password Hashing | PBKDF2 + SHA256 (Django default) |
| Password Validation | 4 validators (similarity, length, common, numeric) |
| Session Management | Django sessions with secure cookies |
| Access Control | `@login_required` decorator on all protected views |
| Role Separation | Staff users blocked from customer login |
| Error Messages | Generic "Invalid credentials" (prevents user enumeration) |
| Cart Isolation | `cart__user=request.user` filter prevents cross-user access |

---

## Database Models

### Entity Relationship Diagram

```
┌──────────┐     ┌──────────────┐     ┌───────────┐
│ Category │────<│   Product    │     │   User    │
│──────────│     │──────────────│     │───────────│
│ id       │     │ id           │     │ id        │
│ name     │     │ name         │     │ username  │
│ desc     │     │ price        │     │ email     │
│ image    │     │ image        │     │ password  │
└──────────┘     │ category_fk  │     └─────┬─────┘
                 │ description  │           │
                 │ tags         │     ┌─────┴─────┐
                 │ created_at   │     │           │
                 └──────────────┘   1:1         1:N
                                      │           │
                                ┌─────┴───┐  ┌────┴─────┐
                                │  Cart   │  │  Order   │
                                │─────────│  │──────────│
                                │ id      │  │ id       │
                                │ user_fk │  │ user_fk  │
                                └────┬────┘  │ full_name│
                                     │       │ phone    │
                                   1:N       │ address  │
                                     │       │ status   │
                                ┌────┴─────┐ │ total    │
                                │ CartItem │ └────┬─────┘
                                │──────────│      │
                                │ id       │    1:N
                                │ cart_fk  │      │
                                │product_fk│ ┌────┴──────┐
                                │ quantity │ │ OrderItem │
                                └──────────┘ │───────────│
                                             │ id        │
                                             │ order_fk  │
                                             │product_fk │
                                             │ quantity   │
                                             │ price     │
                                             └───────────┘
```

---

## API Endpoints

| Method | URL | View | Auth | Description |
|--------|-----|------|------|-------------|
| GET | `/` | HomeView | No | Home page (6 categories, 8 latest products) |
| GET | `/categories/` | CategoryListView | No | All categories |
| GET | `/category/<id>/` | CategoryProductsView | No | Products in category |
| GET | `/products/` | ProductListView | No | All products + search |
| GET | `/product/<id>/` | ProductDetailView | No | Product detail + K-Means recommendations |
| GET | `/add-to-cart/<id>/` | AddToCartView | Yes | Add product to cart |
| GET | `/cart/` | ViewCartView | Yes | View cart |
| POST | `/update-cart/<id>/` | UpdateCartView | Yes | Update cart item quantity |
| POST | `/remove-from-cart/<id>/` | RemoveFromCartView | Yes | Remove item from cart |
| GET/POST | `/checkout/` | CheckoutView | Yes | Cart checkout |
| GET/POST | `/buy-now/<id>/` | BuyNowCheckoutView | Yes | Direct purchase |
| GET | `/order-success/<id>/` | OrderSuccessView | Yes | Order confirmation |
| GET | `/orders/` | OrderHistoryView | Yes | Order history |
| GET/POST | `/register/` | RegisterView | No | User registration |
| GET/POST | `/login/` | LoginView | No | User login |
| GET | `/logout/` | LogoutView | No | User logout |

---

## License

This project is developed as part of an academic project (BCA 6th Semester).

---

## Author

- **Aljesh Raut** — [@aljesh555](https://github.com/aljesh555)
