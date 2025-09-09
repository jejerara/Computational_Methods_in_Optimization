import networkx as nx
import matplotlib.pyplot as plt


class AffichageGraphique:

    def __init__(self, offices, moves, departments,pos):
        self.offices = offices
        self.moves = moves
        self.departments = departments
        self.pos = pos

    def display_graph(self):
        G = nx.DiGraph()
        colors_to_departments = {'red': 'Presidency', 'blue': 'MIDO',
                                 'green': 'Students association', 'orange': 'LAMSADE',
                                 'grey': 'Unoccupied'}
        # Create a dictionary to store the current color of each office
        current_colors = {}
        for n in range(len(self.offices)):
            # Create a node with the office name
            G.add_node(self.offices[n])
            if self.offices[n] in self.departments['Presidency']:
                current_colors[self.offices[n]] = 'red'
            elif self.offices[n] in self.departments['MIDO']:
                current_colors[self.offices[n]] = 'blue'
            elif self.offices[n] in self.departments['Students association']:
                current_colors[self.offices[n]] = 'green'
            elif self.offices[n] in self.departments['LAMSADE']:
                current_colors[self.offices[n]] = 'orange'
            else:
                current_colors[self.offices[n]] = 'grey'

        print("\nOffice | Department")
        print("-------------------")
        for office, color in current_colors.items():
            department = [key for key, value in self.departments.items() if office in value][0]
            print(f"{office} | {department}")

        # Draw the initial state without any edges
        color_map = [current_colors[node] for node in G]
        nx.draw(G, self.pos, with_labels=True, node_color=color_map)
        plt.show()

        for p in range(len(self.moves)):
            # Clear the edges at the start of each phase
            G.clear_edges()
            # Add edges for the moves in the current phase
            for move in self.moves[p]:
                G.add_edge(move[0], move[1])
            print(f"\nPhase {p + 1} :")
            # Create a new dictionary to store the new color of each office
            new_colors = current_colors.copy()
            # Iterate over the moves made during the phase
            for move in self.moves[p]:
                # Update the new color of the destination office to be the current color of the source office
                new_colors[move[1]] = current_colors[move[0]]
                print(f"Office {move[0]} moves to office {move[1]}")

            # Iterate over the moves again to set the color of the source office to gray if it's not the destination of another move
            for move in self.moves[p]:
                if not any(m[1] == move[0] for m in self.moves[p]):
                    new_colors[move[0]] = 'grey'
            # Update the current color dictionary to be the new color dictionary
            current_colors = new_colors

            # Update the color_map based on the current color dictionary
            color_map = [current_colors[node] for node in G]

            nx.draw(G, self.pos, with_labels=True, node_color=color_map)
            plt.show()
