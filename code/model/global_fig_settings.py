import matplotlib.pyplot as plt


fs = 17

# colors = ['#000000', '#F59E0B', '#8C510A', '#7F7F7F', '#BFBFBF', '#D97706']


# PALETTE_1 = {
#     "name": "Palette 1 — Warm Earthy",
#     "colors": {
#         "Black":        "#1A1A1A",
#         "Light Orange": "#F59E0B",
#          "Umber":        "#8B6242",
#         "Slate Grey":   "#707070",
#         "Light Grey":  '#BFBFBF',
#     },
# }

PALETTE_2 = {
    "name": "Palette 2 — Navy & Maroon (Recommended)",
    "colors": {
        "Navy Blue":    "#1b4075",
        #"Maroon":       "#b22425",
        "Maroon":       "#7B3546",
        "Steel Grey":   "#6B7B8D",
        #"Purple" :      "#5d3a7c",
        "Purple" :      "#65569A",
        # "Teal":         "#2E7D7B",
        "Burnt Sienna": "#A0522D",
    },
}

pal = PALETTE_2
colors = [pal['colors'][k] for k in pal['colors']]



stacked_colors = ['#5581bb', '#6fa6cd', '#abcfe4', '#f4ba9d', '#dc8473', '#a36779']

markers = ['d', 'o']
markevery = 4 
lw = 3.7
figsize = [4.5*1.5, 3.9*1.6]
mstyles = [None, 'd', 'v', None, None, None, None]
markersize = 7
# lstyles = ['-', '-', '-', ':', '--', '-']
lstyles = ['-', '-', '-', '--', ':', '-']

plt.rcParams['figure.figsize'] = figsize
plt.rcParams['font.size'] = fs +2 

plt.rcParams['xtick.labelsize'] = fs -3  # Font size for x-axis tick labels
plt.rcParams['ytick.labelsize'] = fs -3 # Font size for y-axis tick labels

plt.rcParams['axes.titlesize'] = fs + 2 
plt.rcParams['axes.labelsize'] = fs
plt.rcParams['legend.fontsize'] = fs - 4  
plt.rcParams['axes.linewidth'] = lw
plt.rcParams['axes.edgecolor'] = 'black'  # Box color
plt.rcParams['axes.linewidth'] = 0.9

plt.rcParams['grid.alpha'] = 0.7
plt.rcParams['grid.linestyle'] = ':'
#plt.rcParams['grid.linewidth'] = 0.5  # Optional: control line width
plt.rcParams['axes.grid'] = True      # Ensure the grid is turned on by default

plt.rcParams['axes.spines.top'] = False  
plt.rcParams['axes.spines.right'] = False